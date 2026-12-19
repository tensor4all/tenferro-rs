# #3204 hostbuf host storage

Adopted `hostbuf` 0.1.0 from crates.io as the single host owner behind
`tenferro_tensor::StorageBuffer::Host` and the CPU buffer pool. `HostBuffer` is
re-exported as `tenferro_tensor::HostBuffer`; `HostAllocation` and `HostData`
move that handle unchanged through promotion, extraction and drop, with no
`Vec` reconstitution and no weak recycler. `BufferPool` uses one `hostbuf::Pool`
per owner for all seven scalar types, keeps exact-layout Vec scratch, lets
hostbuf account full original layout bytes and return state, exposes partial
uninitialized outputs through the hostbuf guard, and forwards cumulative pool
counters through both cache-stats APIs. Verification is recorded on PR #3204.
