- **breaking: the `AllocationGroup` methods that take or return `Tensor` / `TensorRead` are removed in favor of constructors on the tensor types** (#2949). `AllocationGroup::{from_tensors, append_tensor, take_tensor, into_tensor, into_tensor_with_layout, read_view, read_views}` are gone, so the storage layer no longer depends on the tensor types. Behavior, errors and the unchanged-group-on-failure contract are the same. Migrate with this mapping:

  | Before | After |
  |---|---|
  | `AllocationGroup::from_tensors(tensors)` | `Tensor::pack_into_group(tensors)` |
  | `group.append_tensor(t)` | `t.append_to_group(&mut group)` |
  | `group.take_tensor(slot)` | `Tensor::take_from_group(&mut group, slot)` |
  | `group.into_tensor(slot)` | `Tensor::from_group(group, slot)` |
  | `group.into_tensor_with_layout(slot, &layout)` (`#[doc(hidden)]`) | `Tensor::from_group_with_layout(group, slot, &layout)` (`#[doc(hidden)]`) |
  | `group.read_view(slot)` | `TensorRead::from_group(&group, slot)` |
  | `group.read_views(&slots)` | `TensorRead::from_group_slots(&group, &slots)` |
