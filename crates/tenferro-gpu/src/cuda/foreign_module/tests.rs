//! Host-side fake-compiler unit tests for foreign CUDA module caching, key derivation, and
//! bounded LRU eviction (issues #3036, #3035, #2991).

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use super::{
    effective_compile_options, foreign_artifact_key, persistent_filename, ForeignModuleBackend,
    ForeignModuleCache, ModuleOptions, Sha256,
};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tenferro-foreign-module-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temporary foreign-module test dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[derive(Debug)]
struct FakeLoadedModule {
    image: Vec<u8>,
    known_kernels: HashSet<String>,
}

struct FakeBackend {
    arch: String,
    nvrtc_version: String,
    driver_version: String,
    known_kernels: HashSet<String>,
    image_padding: usize,
    compiled_options: Mutex<Vec<Vec<String>>>,
    compile_calls: AtomicU64,
    load_calls: AtomicU64,
    resolve_calls: AtomicU64,
}

impl FakeBackend {
    fn new(arch: &str, nvrtc_version: &str, driver_version: &str, kernels: &[&str]) -> Self {
        Self {
            arch: arch.to_owned(),
            nvrtc_version: nvrtc_version.to_owned(),
            driver_version: driver_version.to_owned(),
            known_kernels: kernels.iter().map(|&name| name.to_owned()).collect(),
            image_padding: 0,
            compiled_options: Mutex::new(Vec::new()),
            compile_calls: AtomicU64::new(0),
            load_calls: AtomicU64::new(0),
            resolve_calls: AtomicU64::new(0),
        }
    }

    fn with_image_padding(mut self, bytes: usize) -> Self {
        self.image_padding = bytes;
        self
    }

    fn compile_calls(&self) -> u64 {
        self.compile_calls.load(Ordering::Relaxed)
    }

    fn load_calls(&self) -> u64 {
        self.load_calls.load(Ordering::Relaxed)
    }

    fn resolve_calls(&self) -> u64 {
        self.resolve_calls.load(Ordering::Relaxed)
    }

    fn last_compiled_options(&self) -> Option<Vec<String>> {
        self.compiled_options
            .lock()
            .expect("lock fake compiler options")
            .last()
            .cloned()
    }
}

impl ForeignModuleBackend for FakeBackend {
    type LoadedModule = FakeLoadedModule;
    type Function = u64;

    fn target_arch(&self) -> String {
        self.arch.clone()
    }

    fn nvrtc_version(&self) -> crate::Result<String> {
        Ok(self.nvrtc_version.clone())
    }

    fn driver_version(&self) -> crate::Result<String> {
        Ok(self.driver_version.clone())
    }

    fn compile(
        &self,
        source: &str,
        effective_options: &[String],
        arch: &str,
    ) -> crate::Result<Vec<u8>> {
        self.compile_calls.fetch_add(1, Ordering::Relaxed);
        self.compiled_options
            .lock()
            .expect("record fake compiler options")
            .push(effective_options.to_vec());
        let mut image = format!(
            "FAKE_CUBIN|arch={arch}|opts={}|src={source}",
            effective_options.join(",")
        )
        .into_bytes();
        if image.len() < self.image_padding {
            image.resize(self.image_padding, b'X');
        }
        Ok(image)
    }

    fn load_module(&self, image: &[u8]) -> crate::Result<Self::LoadedModule> {
        self.load_calls.fetch_add(1, Ordering::Relaxed);
        Ok(FakeLoadedModule {
            image: image.to_vec(),
            known_kernels: self.known_kernels.clone(),
        })
    }

    fn resolve_function(
        &self,
        module: &Self::LoadedModule,
        kernel: &str,
    ) -> crate::Result<Self::Function> {
        self.resolve_calls.fetch_add(1, Ordering::Relaxed);
        if !module.known_kernels.contains(kernel) {
            return Err(crate::Error::invalid_argument(
                "cuda raw module",
                "kernels",
                format!("fake kernel `{kernel}` not found"),
            ));
        }
        // Deterministic non-zero handle from kernel name and image length.
        let sum: u64 = kernel.bytes().fold(module.image.len() as u64, |acc, b| {
            acc.wrapping_mul(31).wrapping_add(u64::from(b))
        });
        Ok(sum.max(1))
    }
}

fn opts(fmad: bool) -> ModuleOptions {
    ModuleOptions {
        fmad,
        max_registers: None,
        extra_options: Vec::new(),
    }
}

fn sha256_hex(input: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input);
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

#[test]
fn sha256_matches_standard_fips_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn effective_options_include_explicit_fmad_and_reject_reserved_flags() {
    let fmad_false = ModuleOptions {
        fmad: false,
        max_registers: Some(64),
        extra_options: vec!["--std=c++17".to_owned(), "-DFOO=1".to_owned()],
    };
    assert_eq!(
        effective_compile_options(&fmad_false).expect("valid fmad=false options"),
        vec![
            "--fmad=false".to_owned(),
            "--maxrregcount=64".to_owned(),
            "--std=c++17".to_owned(),
            "-DFOO=1".to_owned(),
        ]
    );

    let fmad_true = ModuleOptions {
        fmad: true,
        max_registers: None,
        extra_options: Vec::new(),
    };
    assert_eq!(
        effective_compile_options(&fmad_true).expect("valid fmad=true options"),
        vec!["--fmad=true".to_owned()]
    );

    for conflicting in [
        "--fmad=true",
        "--fmad=false",
        "-fmad=false",
        "--fmad",
        "-fmad",
        "--maxrregcount=32",
        "-maxrregcount=32",
        "--maxrregcount",
        "-maxrregcount",
        "--gpu-architecture=sm_80",
        "--gpu-architecture",
        "-arch=sm_80",
        "-arch",
        "--std=c++17\0",
    ] {
        let bad = ModuleOptions {
            fmad: false,
            max_registers: None,
            extra_options: vec![conflicting.to_owned()],
        };
        let err = effective_compile_options(&bad).expect_err(&format!(
            "reserved/invalid option `{conflicting}` must fail"
        ));
        assert!(
            matches!(
                err,
                crate::Error::Validation {
                    source: crate::ValidationError::InvalidArgument { .. },
                    ..
                }
            ),
            "expected InvalidArgument for `{conflicting}`, got {err:?}"
        );
    }
}

#[test]
fn artifact_key_changes_when_any_image_input_changes() {
    let base_opts = effective_compile_options(&ModuleOptions {
        fmad: false,
        max_registers: Some(64),
        extra_options: vec!["--std=c++17".to_owned(), "-DA=1".to_owned()],
    })
    .expect("base options");
    let base = foreign_artifact_key(
        "extern \"C\" __global__ void k() {}",
        &base_opts,
        "sm_80",
        "12.8",
        "12080",
    );
    assert_eq!(base.len(), 64);

    // Identical inputs reproduce the exact same key.
    let repeat = foreign_artifact_key(
        "extern \"C\" __global__ void k() {}",
        &base_opts,
        "sm_80",
        "12.8",
        "12080",
    );
    assert_eq!(base, repeat);

    // Changing source misses.
    let diff_source = foreign_artifact_key(
        "extern \"C\" __global__ void k2() {}",
        &base_opts,
        "sm_80",
        "12.8",
        "12080",
    );
    assert_ne!(base, diff_source);

    // Changing fmad misses.
    let fmad_true_opts = effective_compile_options(&ModuleOptions {
        fmad: true,
        max_registers: Some(64),
        extra_options: vec!["--std=c++17".to_owned(), "-DA=1".to_owned()],
    })
    .expect("fmad=true options");
    let diff_fmad = foreign_artifact_key(
        "extern \"C\" __global__ void k() {}",
        &fmad_true_opts,
        "sm_80",
        "12.8",
        "12080",
    );
    assert_ne!(base, diff_fmad);

    // Changing max_registers misses.
    let diff_regs_opts = effective_compile_options(&ModuleOptions {
        fmad: false,
        max_registers: Some(32),
        extra_options: vec!["--std=c++17".to_owned(), "-DA=1".to_owned()],
    })
    .expect("max_registers=32 options");
    assert_ne!(
        base,
        foreign_artifact_key(
            "extern \"C\" __global__ void k() {}",
            &diff_regs_opts,
            "sm_80",
            "12.8",
            "12080",
        )
    );

    // Reordering extra_options misses.
    let reordered_opts = effective_compile_options(&ModuleOptions {
        fmad: false,
        max_registers: Some(64),
        extra_options: vec!["-DA=1".to_owned(), "--std=c++17".to_owned()],
    })
    .expect("reordered extra options");
    assert_ne!(
        base,
        foreign_artifact_key(
            "extern \"C\" __global__ void k() {}",
            &reordered_opts,
            "sm_80",
            "12.8",
            "12080",
        )
    );

    // Changing arch, NVRTC version, or driver version each miss.
    assert_ne!(
        base,
        foreign_artifact_key(
            "extern \"C\" __global__ void k() {}",
            &base_opts,
            "sm_90",
            "12.8",
            "12080"
        )
    );
    assert_ne!(
        base,
        foreign_artifact_key(
            "extern \"C\" __global__ void k() {}",
            &base_opts,
            "sm_80",
            "12.6",
            "12080"
        )
    );
    assert_ne!(
        base,
        foreign_artifact_key(
            "extern \"C\" __global__ void k() {}",
            &base_opts,
            "sm_80",
            "12.8",
            "12060"
        )
    );
}

#[test]
fn per_runtime_cache_hits_in_memory_and_resolves_additional_kernels_without_reloading() {
    let backend = FakeBackend::new("sm_80", "12.8", "12080", &["k1", "k2"]);
    let mut cache = ForeignModuleCache::new(None, 256 << 20, 64, 256 << 20);
    let source = r#"extern "C" __global__ void k1() {} extern "C" __global__ void k2() {}"#;

    let (key1, mod1, fns1) = cache
        .get_or_load(&backend, source, &["k1"], &opts(false))
        .expect("initial compile and load");
    assert_eq!(backend.compile_calls(), 1);
    assert_eq!(backend.load_calls(), 1);
    assert_eq!(backend.resolve_calls(), 1);
    assert_eq!(
        backend.last_compiled_options(),
        Some(vec!["--fmad=false".to_owned()])
    );
    assert!(fns1.contains_key("k1"));

    // Repeat call in the same runtime hits the in-memory module map: no compile, load, or resolve.
    let (key2, mod2, fns2) = cache
        .get_or_load(&backend, source, &["k1"], &opts(false))
        .expect("in-memory module cache hit");
    assert_eq!(key1, key2);
    assert!(std::sync::Arc::ptr_eq(&mod1, &mod2));
    assert_eq!(fns1["k1"], fns2["k1"]);
    assert_eq!(backend.compile_calls(), 1);
    assert_eq!(backend.load_calls(), 1);
    assert_eq!(backend.resolve_calls(), 1);
    assert_eq!(cache.counters().artifact_cache_hits, 1);

    // Requesting a second kernel from the same source + options reuses the loaded module.
    let (key3, mod3, fns3) = cache
        .get_or_load(&backend, source, &["k2"], &opts(false))
        .expect("resolve second kernel from cached module");
    assert_eq!(key1, key3);
    assert!(std::sync::Arc::ptr_eq(&mod1, &mod3));
    assert!(fns3.contains_key("k2"));
    assert_eq!(backend.compile_calls(), 1);
    assert_eq!(backend.load_calls(), 1);
    assert_eq!(backend.resolve_calls(), 2);

    // Asking for a nonexistent kernel returns InvalidArgument without reloading.
    let missing = cache.get_or_load(&backend, source, &["no_such_kernel"], &opts(false));
    assert!(matches!(
        missing,
        Err(crate::Error::Validation {
            source: crate::ValidationError::InvalidArgument { .. },
            ..
        })
    ));
    assert_eq!(backend.compile_calls(), 1);
    assert_eq!(backend.load_calls(), 1);

    // Flipping fmad misses and recompiles with `--fmad=true`.
    let (key4, mod4, _) = cache
        .get_or_load(&backend, source, &["k1"], &opts(true))
        .expect("fmad=true miss compiles separately");
    assert_ne!(key1, key4);
    assert!(!std::sync::Arc::ptr_eq(&mod1, &mod4));
    assert_eq!(backend.compile_calls(), 2);
    assert_eq!(backend.load_calls(), 2);
    assert_eq!(
        backend.last_compiled_options(),
        Some(vec!["--fmad=true".to_owned()])
    );
}

#[test]
fn persistent_cache_serves_second_cache_instance_without_compiling() {
    let dir = TempDir::new("xproc");
    let source = r#"extern "C" __global__ void add_one(float* x) { x[0] += 1.0f; }"#;

    // Process A: cold compile publishes to the shared artifact directory.
    let backend_a = FakeBackend::new("sm_80", "12.8", "12080", &["add_one"]);
    let mut cache_a = ForeignModuleCache::new(Some(dir.path.clone()), 256 << 20, 64, 256 << 20);
    let (key_a, _, _) = cache_a
        .get_or_load(&backend_a, source, &["add_one"], &opts(false))
        .expect("process A compile");
    assert_eq!(backend_a.compile_calls(), 1);
    assert_eq!(backend_a.load_calls(), 1);
    assert_eq!(cache_a.counters().compile_attempts, 1);
    assert_eq!(cache_a.counters().disk_writes, 1);

    // Visible through `t4a_cuda_runtime::artifact_dir_stats`.
    let stats = t4a_cuda_runtime::artifact_dir_stats(&dir.path).expect("stat artifact dir");
    assert_eq!(stats.entries, 1);
    assert!(stats.bytes > 0);
    assert!(dir.path.join(persistent_filename(&key_a)).is_file());

    // Process B: fresh in-memory cache reads from disk with ZERO compiler invocations.
    let backend_b = FakeBackend::new("sm_80", "12.8", "12080", &["add_one"]);
    let mut cache_b = ForeignModuleCache::new(Some(dir.path.clone()), 256 << 20, 64, 256 << 20);
    let (key_b, mod_b1, _) = cache_b
        .get_or_load(&backend_b, source, &["add_one"], &opts(false))
        .expect("process B warm disk read");
    assert_eq!(key_a, key_b);
    assert_eq!(
        backend_b.compile_calls(),
        0,
        "warm disk read must not compile"
    );
    assert_eq!(backend_b.load_calls(), 1);
    assert_eq!(cache_b.counters().compile_attempts, 0);
    assert_eq!(cache_b.counters().disk_hits, 1);
    assert_eq!(cache_b.counters().module_loads, 1);

    // Second call in Process B hits in-memory module map, skipping load-from-disk too.
    let (_, mod_b2, _) = cache_b
        .get_or_load(&backend_b, source, &["add_one"], &opts(false))
        .expect("process B in-memory hit");
    assert!(std::sync::Arc::ptr_eq(&mod_b1, &mod_b2));
    assert_eq!(backend_b.compile_calls(), 0);
    assert_eq!(backend_b.load_calls(), 1);
    assert_eq!(cache_b.counters().disk_hits, 1);
    assert_eq!(cache_b.counters().artifact_cache_hits, 2);

    // Changing fmad, arch, NVRTC version, or driver version in Process B produces a miss.
    cache_b
        .get_or_load(&backend_b, source, &["add_one"], &opts(true))
        .expect("fmad flip misses disk");
    assert_eq!(backend_b.compile_calls(), 1);

    let backend_other_arch = FakeBackend::new("sm_90", "12.8", "12080", &["add_one"]);
    let mut cache_other_arch =
        ForeignModuleCache::new(Some(dir.path.clone()), 256 << 20, 64, 256 << 20);
    cache_other_arch
        .get_or_load(&backend_other_arch, source, &["add_one"], &opts(false))
        .expect("arch change misses disk");
    assert_eq!(backend_other_arch.compile_calls(), 1);

    let backend_other_nvrtc = FakeBackend::new("sm_80", "12.6", "12080", &["add_one"]);
    let mut cache_other_nvrtc =
        ForeignModuleCache::new(Some(dir.path.clone()), 256 << 20, 64, 256 << 20);
    cache_other_nvrtc
        .get_or_load(&backend_other_nvrtc, source, &["add_one"], &opts(false))
        .expect("nvrtc version change misses disk");
    assert_eq!(backend_other_nvrtc.compile_calls(), 1);

    let backend_other_driver = FakeBackend::new("sm_80", "12.8", "12060", &["add_one"]);
    let mut cache_other_driver =
        ForeignModuleCache::new(Some(dir.path.clone()), 256 << 20, 64, 256 << 20);
    cache_other_driver
        .get_or_load(&backend_other_driver, source, &["add_one"], &opts(false))
        .expect("driver version change misses disk");
    assert_eq!(backend_other_driver.compile_calls(), 1);

    // `t4a_cuda_runtime::clear_artifact_dir` clears all published foreign images.
    let cleared = t4a_cuda_runtime::clear_artifact_dir(&dir.path).expect("clear artifact dir");
    assert_eq!(cleared.entries, 5);
    assert_eq!(
        t4a_cuda_runtime::artifact_dir_stats(&dir.path)
            .expect("stat empty artifact dir")
            .entries,
        0
    );
}

#[test]
fn persistent_cache_shares_lru_bound_with_catalogue_images() {
    let dir = TempDir::new("eviction");
    // Seed an older catalogue image that shares the same persistent directory.
    let catalogue_file = dir.path.join("v1-catalogue-0000000000000001.cubin");
    std::fs::write(&catalogue_file, vec![b'C'; 256]).expect("seed catalogue image");
    let old_time = SystemTime::now()
        .checked_sub(Duration::from_secs(120))
        .expect("compute older timestamp");
    std::fs::File::options()
        .write(true)
        .open(&catalogue_file)
        .and_then(|f| f.set_modified(old_time))
        .expect("backdate catalogue image");

    // Bound of 512 bytes: holds at most two 256-byte images.
    let backend = FakeBackend::new("sm_80", "12.8", "12080", &["k"]).with_image_padding(256);
    let mut cache = ForeignModuleCache::new(Some(dir.path.clone()), 512, 64, 256 << 20);

    // 1st foreign image (256 B) fits alongside the 256 B catalogue image -> total 512 B, 0 evictions.
    let (key1, _, _) = cache
        .get_or_load(
            &backend,
            "extern \"C\" __global__ void k() { /*1*/ }",
            &["k"],
            &opts(false),
        )
        .expect("first foreign image fits");
    assert_eq!(cache.counters().dir_evictions, 0);
    let stats1 = t4a_cuda_runtime::artifact_dir_stats(&dir.path).expect("stats after 1st foreign");
    assert_eq!(stats1.entries, 2);
    assert_eq!(stats1.bytes, 512);

    // 2nd foreign image (256 B) pushes total to 768 B > 512 B -> evicts the oldest (catalogue) file.
    let (key2, _, _) = cache
        .get_or_load(
            &backend,
            "extern \"C\" __global__ void k() { /*2*/ }",
            &["k"],
            &opts(false),
        )
        .expect("second foreign image evicts oldest");
    assert_eq!(cache.counters().dir_evictions, 1);
    assert!(
        !catalogue_file.exists(),
        "oldest catalogue image should have been evicted under the shared bound"
    );
    assert!(dir.path.join(persistent_filename(&key1)).is_file());
    assert!(dir.path.join(persistent_filename(&key2)).is_file());
    let stats2 = t4a_cuda_runtime::artifact_dir_stats(&dir.path).expect("stats after eviction");
    assert_eq!(stats2.entries, 2);
    assert!(stats2.bytes <= 512);

    // An image larger than the whole bound is neither published nor allowed to evict existing files.
    let huge_backend = FakeBackend::new("sm_80", "12.8", "12080", &["k"]).with_image_padding(1024);
    let (key_huge, _, _) = cache
        .get_or_load(
            &huge_backend,
            "extern \"C\" __global__ void k() { /*huge*/ }",
            &["k"],
            &opts(false),
        )
        .expect("oversized image still loads in memory");
    assert!(!dir.path.join(persistent_filename(&key_huge)).exists());
    assert_eq!(cache.counters().dir_evictions, 1);
    assert_eq!(
        t4a_cuda_runtime::artifact_dir_stats(&dir.path)
            .expect("stats unchanged after oversized image")
            .entries,
        2
    );

    // Bound of 0 serves existing disk images on read but publishes no new ones.
    cache.set_dir_max_bytes(0);
    let mut reader = ForeignModuleCache::new(Some(dir.path.clone()), 0, 64, 256 << 20);
    reader
        .get_or_load(
            &backend,
            "extern \"C\" __global__ void k() { /*1*/ }",
            &["k"],
            &opts(false),
        )
        .expect("zero bound still reads existing cached image");
    assert_eq!(reader.counters().compile_attempts, 0);
    assert_eq!(reader.counters().disk_hits, 1);
    let (key3, _, _) = reader
        .get_or_load(
            &backend,
            "extern \"C\" __global__ void k() { /*3*/ }",
            &["k"],
            &opts(false),
        )
        .expect("zero bound compiles without writing");
    assert_eq!(reader.counters().compile_attempts, 1);
    assert_eq!(reader.counters().disk_writes, 0);
    assert!(!dir.path.join(persistent_filename(&key3)).exists());
}

#[test]
fn empty_corrupt_disk_entry_is_treated_as_miss_and_replaced() {
    let dir = TempDir::new("corrupt");
    let source = r#"extern "C" __global__ void k() {}"#;
    let effective = effective_compile_options(&opts(false)).expect("effective options");
    let key = foreign_artifact_key(source, &effective, "sm_80", "12.8", "12080");
    let path = dir.path.join(persistent_filename(&key));
    std::fs::write(&path, b"").expect("seed empty corrupt file");

    let backend = FakeBackend::new("sm_80", "12.8", "12080", &["k"]);
    let mut cache = ForeignModuleCache::new(Some(dir.path.clone()), 256 << 20, 64, 256 << 20);
    cache
        .get_or_load(&backend, source, &["k"], &opts(false))
        .expect("recompiles over empty corrupt file");
    assert_eq!(backend.compile_calls(), 1);
    assert_eq!(cache.counters().disk_hits, 0);
    assert_eq!(cache.counters().disk_writes, 1);
    assert!(!std::fs::read(&path)
        .expect("read repaired image")
        .is_empty());
}

#[test]
fn memory_only_mode_skips_disk_persistence_and_evicts_in_memory_lru() {
    let backend = FakeBackend::new("sm_80", "12.8", "12080", &["k"]).with_image_padding(128);
    // Capacity of 2 entries in memory, no persistent directory.
    let mut cache = ForeignModuleCache::new(None, 256 << 20, 2, 1024);

    let src1 = "extern \"C\" __global__ void k() { /*m1*/ }";
    let src2 = "extern \"C\" __global__ void k() { /*m2*/ }";
    let src3 = "extern \"C\" __global__ void k() { /*m3*/ }";

    let (_, mod1, _) = cache
        .get_or_load(&backend, src1, &["k"], &opts(false))
        .expect("load m1");
    let (_, _, _) = cache
        .get_or_load(&backend, src2, &["k"], &opts(false))
        .expect("load m2");
    assert_eq!(cache.in_memory_len(), 2);

    // Touch m1 so m2 becomes the least recently used entry.
    let (_, mod1_again, _) = cache
        .get_or_load(&backend, src1, &["k"], &opts(false))
        .expect("touch m1");
    assert!(std::sync::Arc::ptr_eq(&mod1, &mod1_again));

    // Loading m3 evicts m2 (LRU), keeping m1 and m3.
    let (_, _, _) = cache
        .get_or_load(&backend, src3, &["k"], &opts(false))
        .expect("load m3 and evict m2");
    assert_eq!(cache.in_memory_len(), 2);
    assert_eq!(backend.compile_calls(), 3);

    // m1 is still cached in memory; m2 must recompile because persistence is disabled.
    cache
        .get_or_load(&backend, src1, &["k"], &opts(false))
        .expect("m1 still cached");
    assert_eq!(backend.compile_calls(), 3);
    cache
        .get_or_load(&backend, src2, &["k"], &opts(false))
        .expect("m2 recompiles after eviction");
    assert_eq!(backend.compile_calls(), 4);
    assert_eq!(cache.counters().disk_writes, 0);

    // Clearing in-memory entries drops the cache's own references while `mod1` stays valid.
    cache.clear_in_memory();
    assert_eq!(cache.in_memory_len(), 0);
    assert!(!mod1.image.is_empty());
}

#[test]
fn invalid_source_and_kernel_names_are_rejected_before_compiling() {
    let backend = FakeBackend::new("sm_80", "12.8", "12080", &["k"]);
    let mut cache = ForeignModuleCache::new(None, 256 << 20, 64, 256 << 20);

    for (source, kernels) in [
        ("", &["k"][..]),
        ("   \n\t ", &["k"][..]),
        ("extern \"C\" \0 __global__ void k() {}", &["k"][..]),
        ("extern \"C\" __global__ void k() {}", &[""][..]),
        ("extern \"C\" __global__ void k() {}", &["k\0"][..]),
    ] {
        let err = cache
            .get_or_load(&backend, source, kernels, &opts(false))
            .expect_err("invalid source or kernel name must fail");
        assert!(matches!(
            err,
            crate::Error::Validation {
                source: crate::ValidationError::InvalidArgument { .. },
                ..
            }
        ));
    }
    assert_eq!(
        backend.compile_calls(),
        0,
        "validation failures must not invoke the compiler"
    );
}

#[test]
fn module_handle_validates_launch_dimensions_and_kernel_membership() {
    use std::collections::HashMap;
    use std::sync::Arc;

    use super::{CachedCuFunction, LoadedCuModule, ModuleHandle};

    let loaded = Arc::new(LoadedCuModule {
        context: std::ptr::null_mut(),
        module: std::ptr::null_mut(),
    });
    let mut functions = HashMap::new();
    functions.insert("known".to_owned(), CachedCuFunction(std::ptr::null_mut()));
    let handle = ModuleHandle::new(0, "deadbeef".to_owned(), loaded, functions);

    assert_eq!(handle.artifact_key(), "deadbeef");
    assert!(format!("{handle:?}").contains("deadbeef"));
    assert!(handle.function("known").is_ok());

    let unknown = handle
        .function("unknown")
        .expect_err("unrequested kernel must be rejected");
    assert!(matches!(
        unknown,
        crate::Error::Validation {
            source: crate::ValidationError::InvalidArgument { .. },
            ..
        }
    ));

    for bad_grid in [(0, 1, 1), (1, 0, 1), (1, 1, 0)] {
        // SAFETY: validation fails before any CUDA driver call.
        let err = unsafe { handle.launch("known", bad_grid, (1, 1, 1), 0, &mut []) }
            .expect_err("zero grid dimension must fail");
        assert!(matches!(
            err,
            crate::Error::Validation {
                source: crate::ValidationError::InvalidArgument { .. },
                ..
            }
        ));
    }

    for bad_block in [(0, 1, 1), (1, 0, 1), (1, 1, 0)] {
        // SAFETY: validation fails before any CUDA driver call.
        let err = unsafe { handle.launch("known", (1, 1, 1), bad_block, 0, &mut []) }
            .expect_err("zero block dimension must fail");
        assert!(matches!(
            err,
            crate::Error::Validation {
                source: crate::ValidationError::InvalidArgument { .. },
                ..
            }
        ));
    }

    // SAFETY: unknown kernel check fails before any CUDA driver call.
    let err = unsafe { handle.launch("unknown", (1, 1, 1), (1, 1, 1), 0, &mut []) }
        .expect_err("launching an unrequested kernel must fail");
    assert!(matches!(
        err,
        crate::Error::Validation {
            source: crate::ValidationError::InvalidArgument { .. },
            ..
        }
    ));
}
