use std::collections::HashSet;

use tenferro_tensor::{DotGeneralConfig, Tensor, TensorDot, TensorElementwise, TensorRead};
use threadteam::{CoreId, NodeKey, Topology};

use super::*;
use crate::{CpuBatchPolicy, CpuBatchStrategy, CpuEngine, CpuPlanCache, Pool};

/// Allowed CPUs usable in `PoolBuilder::cpus` on this test runner.
///
/// On Linux `PoolBuilder::cpus` requires every CPU to lie inside the calling
/// thread's affinity mask; off Linux any id `< 1024` is accepted so synthetic
/// 8-CPU topologies work regardless of core count.
fn usable_test_cpus() -> Vec<CoreId> {
    if let Some(mask) = read_thread_affinity_cpus() {
        if !mask.is_empty() {
            return mask;
        }
    }
    (0..8).map(CoreId::new).collect()
}

/// Build a synthetic `Topology` where each slice in `node_slices` is its own
/// socket, NUMA node, LLC domain, and one-CPU-per-core set.
fn topology_from_nodes(node_slices: &[&[CoreId]]) -> Topology {
    let cores: Vec<&[CoreId]> = node_slices.iter().flat_map(|node| node.chunks(1)).collect();
    Topology::from_cpu_sets(node_slices, node_slices, node_slices, &cores, &[])
        .expect("synthetic node partition builds valid topology")
}

fn engine_cpus(engine: &CpuEngine) -> Vec<CoreId> {
    let topology = engine
        .topology()
        .expect("per-NUMA-node engine exposes its restricted topology");
    assert_eq!(
        topology.node_count(),
        1,
        "each per-node engine topology must cover exactly one NUMA node"
    );
    topology
        .nodes()
        .next()
        .expect("restricted topology has one node")
        .1
        .to_vec()
}

fn matmul_2x2(engine: &mut CpuEngine, a: &[f64], b: &[f64]) -> Vec<f64> {
    let lhs = Tensor::from_vec_col_major(vec![2, 2], a.to_vec()).expect("2x2 lhs tensor");
    let rhs = Tensor::from_vec_col_major(vec![2, 2], b.to_vec()).expect("2x2 rhs tensor");
    let config = DotGeneralConfig {
        lhs_contracting_dims: tinyvec::tiny_vec!([usize; 4] => 1),
        rhs_contracting_dims: tinyvec::tiny_vec!([usize; 4] => 0),
        lhs_batch_dims: tinyvec::TinyVec::new(),
        rhs_batch_dims: tinyvec::TinyVec::new(),
    };
    let out = engine
        .dot_general_read(
            TensorRead::from_tensor(&lhs),
            TensorRead::from_tensor(&rhs),
            &config,
        )
        .expect("2x2 dot_general succeeds");
    out.as_slice::<f64>()
        .expect("dot_general output is f64")
        .to_vec()
}

#[test]
fn injected_four_node_topology_builds_four_disjoint_engines() {
    let avail = usable_test_cpus();
    assert!(
        avail.len() >= 4,
        "expected at least 4 available CPUs for 4-node topology test, got {}",
        avail.len()
    );

    // Distribute available CPUs across 4 nodes; on >= 6 CPUs give unequal
    // widths so both multi-thread and width-1 nodes are exercised together.
    let (n0, n1, n2, n3): (&[CoreId], &[CoreId], &[CoreId], &[CoreId]) = if avail.len() >= 6 {
        (&avail[0..1], &avail[1..3], &avail[3..4], &avail[4..])
    } else {
        (&avail[0..1], &avail[1..2], &avail[2..3], &avail[3..4])
    };
    let expected_slices = [n0, n1, n2, n3];
    let all_cpus: Vec<CoreId> = expected_slices
        .iter()
        .flat_map(|s| s.iter().copied())
        .collect();
    let topology = topology_from_nodes(&expected_slices);
    let expected_nodes: Vec<(NodeKey, Vec<CoreId>)> = topology
        .nodes()
        .map(|(key, cpus)| (key, cpus.to_vec()))
        .collect();
    assert_eq!(expected_nodes.len(), 4);

    let options = PerNumaNodeOptions::new()
        .with_topology(topology)
        .with_cpus(&all_cpus);
    let engines = CpuEngine::per_numa_node(options).expect("4-node per_numa_node builds 4 engines");
    assert_eq!(engines.len(), 4);

    let mut seen_keys = HashSet::new();
    let mut seen_cpus = HashSet::new();
    for ((returned_key, engine), (expected_key, expected_cpus)) in
        engines.iter().zip(expected_nodes.iter())
    {
        assert_eq!(returned_key, expected_key);
        assert!(!returned_key.is_unknown());
        assert!(
            seen_keys.insert(*returned_key),
            "node keys must be pairwise distinct"
        );

        let actual_cpus = engine_cpus(engine);
        assert_eq!(&actual_cpus, expected_cpus);
        for cpu in &actual_cpus {
            assert!(
                seen_cpus.insert(*cpu),
                "CPU {} appeared in more than one per-node engine",
                cpu.get()
            );
        }

        assert_eq!(engine.num_threads(), expected_cpus.len());
        assert_eq!(engine.has_team(), expected_cpus.len() > 1);
        // BufferPool and workspaces start empty: nothing pre-touched on the main thread.
        assert_eq!(engine.buffer_pool_len(), 0);
        assert_eq!(engine.buffer_pool_stats().capacity_bytes, 0);
    }

    let expected_all: HashSet<CoreId> = all_cpus.into_iter().collect();
    assert_eq!(seen_cpus, expected_all);

    // Run independent work concurrently across all 4 engines (caller-owned distribution).
    let a = [1.0, 2.0, 3.0, 4.0];
    let b = [5.0, 6.0, 7.0, 8.0];
    let expected = [23.0, 34.0, 31.0, 46.0];
    let outputs: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let handles: Vec<_> = engines
            .into_iter()
            .map(|(_key, mut engine)| scope.spawn(move || matmul_2x2(&mut engine, &a, &b)))
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("per-node worker thread finished"))
            .collect()
    });
    for out in outputs {
        assert_eq!(out, expected);
    }
}

#[test]
fn unequal_node_widths_produce_matching_engine_widths() {
    let avail = usable_test_cpus();
    assert!(
        avail.len() >= 4,
        "expected at least 4 available CPUs for unequal-width test, got {}",
        avail.len()
    );

    // Works even on a 4-CPU CI runner: 2 nodes of widths 1 and 3.
    let nodes = [&avail[0..1], &avail[1..4]];
    let all_cpus: Vec<CoreId> = avail[0..4].to_vec();
    let topology = topology_from_nodes(&nodes);

    let mut engines = CpuEngine::per_numa_node(
        PerNumaNodeOptions::new()
            .with_topology(topology)
            .with_cpus(&all_cpus),
    )
    .expect("unequal-width 2-node topology builds");
    assert_eq!(engines.len(), 2);

    assert_eq!(engines[0].1.num_threads(), 1);
    assert!(!engines[0].1.has_team());
    assert_eq!(engine_cpus(&engines[0].1), vec![avail[0]]);

    assert_eq!(engines[1].1.num_threads(), 3);
    assert!(engines[1].1.has_team());
    assert_eq!(engine_cpus(&engines[1].1), avail[1..4].to_vec());

    // Width-1 pinned engine executes normally with budget 1 and no team.
    let carries_team = engines[0]
        .1
        .with_exec(|exec| (exec.budget(), exec.token().carries_team()))
        .expect("width-1 pinned engine exec succeeds");
    assert_eq!(carries_team, (1, false));

    let lhs = Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0]).expect("lhs vector");
    let rhs = Tensor::from_vec_col_major(vec![3], vec![4.0_f64, 5.0, 6.0]).expect("rhs vector");
    let sum0 = engines[0]
        .1
        .add_read(TensorRead::from_tensor(&lhs), TensorRead::from_tensor(&rhs))
        .expect("width-1 add succeeds");
    let sum1 = engines[1]
        .1
        .add_read(TensorRead::from_tensor(&lhs), TensorRead::from_tensor(&rhs))
        .expect("width-3 add succeeds");
    assert_eq!(
        sum0.as_slice::<f64>().expect("sum0 f64 slice"),
        &[5.0, 7.0, 9.0]
    );
    assert_eq!(
        sum1.as_slice::<f64>().expect("sum1 f64 slice"),
        &[5.0, 7.0, 9.0]
    );
}

#[test]
fn unclassified_cpus_fail_as_a_whole_with_named_variant() {
    let avail = usable_test_cpus();
    assert!(avail.len() >= 4);

    let nodes = [&avail[0..1], &avail[1..2], &avail[2..3], &avail[3..4]];
    let topology = topology_from_nodes(&nodes);

    let extra_hi = CoreId::new(905);
    let extra_lo = CoreId::new(900);
    let requested = vec![avail[0], avail[1], extra_hi, avail[2], avail[3], extra_lo];

    let err = CpuEngine::per_numa_node(
        PerNumaNodeOptions::new()
            .with_topology(topology)
            .with_cpus(&requested),
    )
    .expect_err("unclassified CPUs must return an error");

    assert_eq!(
        err,
        PerNumaNodeError::UnclassifiedCpus {
            cpus: vec![extra_lo, extra_hi],
        }
    );
    let message = err.to_string();
    assert!(
        message.contains("900") && message.contains("905"),
        "error message should name unclassified CPUs, got: {message}"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn linux_default_mask_unclassified_cpus_are_reported_when_topology_omits_them() {
    let Some(mask) = read_thread_affinity_cpus() else {
        return;
    };
    if mask.len() < 2 {
        return;
    }

    // Inject a topology that covers all mask CPUs except the last one.
    let partial = &mask[..mask.len() - 1];
    let omitted = mask[mask.len() - 1];
    let topology = topology_from_nodes(&[partial]);

    let err = CpuEngine::per_numa_node(PerNumaNodeOptions::new().with_topology(topology))
        .expect_err("omitted affinity-mask CPU must fail classification");
    assert_eq!(
        err,
        PerNumaNodeError::UnclassifiedCpus {
            cpus: vec![omitted],
        }
    );
}

#[test]
fn single_node_topology_matches_ordinary_engine_on_same_cpus() {
    // Both construction paths see the same injected one-node topology and CPU
    // set, so every assertion runs whatever the host's real NUMA layout is.
    let avail = usable_test_cpus();
    let single = topology_from_nodes(&[&avail]);

    let ordinary_pool = Pool::builder()
        .topology(single.clone())
        .cpus(&avail)
        .threads(avail.len())
        .build()
        .expect("ordinary pool on the injected single-node topology builds");
    let mut ordinary = CpuEngine::new(ordinary_pool);

    let mut per_node = CpuEngine::per_numa_node(
        PerNumaNodeOptions::new()
            .with_topology(single)
            .with_cpus(&avail),
    )
    .expect("injected single-node topology builds one engine");
    assert_eq!(per_node.len(), 1);
    let (node_key, engine) = &mut per_node[0];
    assert!(!node_key.is_unknown());

    assert_eq!(engine.num_threads(), ordinary.num_threads());
    assert_eq!(engine.has_team(), ordinary.has_team());
    assert_eq!(engine.num_threads(), avail.len());
    assert_eq!(engine.has_team(), avail.len() > 1);
    assert_eq!(engine_cpus(engine), avail);
    if ordinary.has_team() {
        assert_eq!(engine_cpus(&ordinary), avail);
    }

    for (a, b) in [
        ([1.5, -2.0, 3.25, 4.0], [0.5, 1.25, -3.0, 2.0]),
        ([2.0, 0.0, 0.0, 3.0], [4.0, 1.0, 2.0, 5.0]),
    ] {
        assert_eq!(
            matmul_2x2(engine, &a, &b),
            matmul_2x2(&mut ordinary, &a, &b)
        );
    }
}

#[test]
fn partial_cpu_subset_skips_empty_nodes_and_preserves_node_keys() {
    let avail = usable_test_cpus();
    assert!(avail.len() >= 4);

    let nodes = [&avail[0..1], &avail[1..2], &avail[2..3], &avail[3..4]];
    let topology = topology_from_nodes(&nodes);
    let all_keys: Vec<NodeKey> = topology.nodes().map(|(k, _)| k).collect();

    // Select only CPUs from nodes 0 and 2.
    let subset = [avail[0], avail[2]];
    let engines = CpuEngine::per_numa_node(
        PerNumaNodeOptions::new()
            .with_topology(topology)
            .with_cpus(subset),
    )
    .expect("subset spanning nodes 0 and 2 builds 2 engines");
    assert_eq!(engines.len(), 2);
    assert_eq!(engines[0].0, all_keys[0]);
    assert_eq!(engines[1].0, all_keys[2]);
    assert_eq!(engine_cpus(&engines[0].1), vec![avail[0]]);
    assert_eq!(engine_cpus(&engines[1].1), vec![avail[2]]);
}

#[test]
fn options_validation_and_forwarding_behave_as_documented() {
    let avail = usable_test_cpus();
    assert!(avail.len() >= 2);
    let c0 = avail[0];

    assert_eq!(
        CpuEngine::per_numa_node(PerNumaNodeOptions::new().with_cpus([]))
            .expect_err("empty CPU set fails"),
        PerNumaNodeError::EmptyCpuSet
    );
    assert_eq!(
        CpuEngine::per_numa_node(PerNumaNodeOptions::new().with_cpus([c0, c0]))
            .expect_err("duplicate CPU fails"),
        PerNumaNodeError::DuplicateCpu(c0)
    );
    assert_eq!(
        CpuEngine::per_numa_node(PerNumaNodeOptions::new().with_max_threads_per_node(0))
            .expect_err("zero max_threads_per_node fails"),
        PerNumaNodeError::ZeroThreadsPerNode
    );

    let plans = CpuPlanCache::new();
    let policy = CpuBatchPolicy::new(CpuBatchStrategy::Sequential);
    let topology = topology_from_nodes(&[&avail[0..2]]);
    let options = PerNumaNodeOptions::new()
        .with_topology(topology)
        .with_cpus(&avail[0..2])
        .with_max_threads_per_node(1)
        .with_stack_size(8 << 20)
        .with_plan_cache(plans.clone())
        .with_batch_policy(policy);
    let debug = format!("{options:?}");
    assert!(debug.contains("PerNumaNodeOptions"));

    let engines = CpuEngine::per_numa_node(options).expect("configured options succeed");
    assert_eq!(engines.len(), 1);
    assert_eq!(engines[0].1.num_threads(), 1);
    assert!(!engines[0].1.has_team());
    assert!(engines[0].1.plan_cache().shares_with(&plans));
    assert_eq!(engines[0].1.batch_policy(), policy);
    assert_eq!(engine_cpus(&engines[0].1), avail[0..2].to_vec());
}

#[cfg(target_os = "linux")]
#[test]
fn pool_build_failure_for_cpu_outside_mask_surfaces_typed_error() {
    let Some(mask) = read_thread_affinity_cpus() else {
        return;
    };
    let Some(outside) = (0..1024)
        .map(CoreId::new)
        .find(|cpu| mask.binary_search(cpu).is_err())
    else {
        return;
    };

    let topology = topology_from_nodes(&[&[outside]]);
    let expected_key = topology.nodes().next().expect("single node").0;
    let err = CpuEngine::per_numa_node(
        PerNumaNodeOptions::new()
            .with_topology(topology)
            .with_cpus([outside]),
    )
    .expect_err("CPU outside affinity mask must fail pool build");

    assert_eq!(
        err,
        PerNumaNodeError::PoolBuild {
            node: expected_key,
            source: threadteam::Error::CpuOutsideMask(outside.get()),
        }
    );
}

#[test]
fn cpulist_parser_handles_ranges_singles_and_invalid_inputs() {
    let ids = |xs: &[usize]| xs.iter().copied().map(CoreId::new).collect::<Vec<_>>();
    assert_eq!(parse_cpulist("0"), Some(ids(&[0])));
    assert_eq!(parse_cpulist("4-7"), Some(ids(&[4, 5, 6, 7])));
    assert_eq!(
        parse_cpulist(" 0-2, 8, 10-11, 2 "),
        Some(ids(&[0, 1, 2, 8, 10, 11]))
    );
    assert_eq!(parse_cpulist(""), None);
    assert_eq!(parse_cpulist("   "), None);
    assert_eq!(parse_cpulist("0,,1"), None);
    assert_eq!(parse_cpulist("5-2"), None);
    assert_eq!(parse_cpulist("abc"), None);

    let fake_status = "Name:\tworker\nCpus_allowed:\tff0\nCpus_allowed_list:\t4-6,9\n";
    assert_eq!(
        parse_status_cpus_allowed_list(fake_status),
        Some(ids(&[4, 5, 6, 9]))
    );
    assert_eq!(parse_status_cpus_allowed_list("Name:\tworker\n"), None);
}

#[test]
fn engine_topology_accessor_distinguishes_serial_and_pooled_engines() {
    assert!(CpuEngine::serial().topology().is_none());
    let pool = Pool::builder().threads(2).build().expect("2-thread pool");
    let engine = CpuEngine::new(pool);
    assert!(engine.topology().is_some());
}

#[test]
fn unreadable_affinity_mask_fails_instead_of_using_topology_cpus() {
    let cpus = [CoreId::new(0), CoreId::new(1)];
    let topology = topology_from_nodes(&[&cpus]);
    assert_eq!(
        resolve_allowed_cpus(None, &topology, || AffinityMask::Unreadable),
        Err(PerNumaNodeError::AffinityMaskUnavailable)
    );
}

#[test]
fn known_affinity_mask_is_used_even_when_topology_lists_more_cpus() {
    let node = [CoreId::new(0), CoreId::new(1), CoreId::new(2)];
    let topology = topology_from_nodes(&[&node]);
    let mask = vec![CoreId::new(0), CoreId::new(2)];
    assert_eq!(
        resolve_allowed_cpus(None, &topology, || AffinityMask::Known(mask.clone())),
        Ok(mask.clone())
    );
    // A known mask that the topology does not fully cover is still reported.
    let wider = vec![CoreId::new(0), CoreId::new(5)];
    let allowed = resolve_allowed_cpus(None, &topology, || AffinityMask::Known(wider.clone()))
        .expect("known mask is taken as given");
    assert_eq!(
        classify_cpus_by_node(&topology, &allowed),
        Err(PerNumaNodeError::UnclassifiedCpus {
            cpus: vec![CoreId::new(5)],
        })
    );
}

#[test]
fn platform_without_affinity_mask_uses_every_topology_cpu() {
    let a = [CoreId::new(3), CoreId::new(1)];
    let b = [CoreId::new(2)];
    let topology = topology_from_nodes(&[&a, &b]);
    assert_eq!(
        resolve_allowed_cpus(None, &topology, || AffinityMask::Unsupported),
        Ok(vec![CoreId::new(1), CoreId::new(2), CoreId::new(3)])
    );
}

#[test]
fn explicit_cpus_skip_reading_the_affinity_mask() {
    let cpus = [CoreId::new(0)];
    let topology = topology_from_nodes(&[&cpus]);
    assert_eq!(
        resolve_allowed_cpus(Some(vec![CoreId::new(0)]), &topology, || {
            panic!("explicit CPUs must not read the calling thread's mask")
        }),
        Ok(vec![CoreId::new(0)])
    );
}

#[test]
fn affinity_mask_unavailable_error_names_the_remedy() {
    let message = PerNumaNodeError::AffinityMaskUnavailable.to_string();
    assert!(message.contains("with_cpus"), "{message}");
}
