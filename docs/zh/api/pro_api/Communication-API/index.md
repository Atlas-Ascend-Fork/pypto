# 通信类API

通信类API基于HCCL通信域和对称窗口（Window），提供设备侧多卡通信接口。通信编程模式与完整示例参见[通信算子开发](../../../guide/programming_guide/pro/communication_development/index.md)。

```{toctree}
:maxdepth: 1
:titlesonly:

basic_data_structures/index
create_window
get_topology
Window
Window-channel_at
barrier
channel
Channel-init
Channel-remote_ptr
Channel-write
Channel-read
Channel-read_reduce
Channel-write_reduce
Channel-atomic_fetch_add
Channel-atomic_cas
Channel-write_notify
Channel-nop
Channel-submit
Channel-drain
Channel-try_drain
Channel-lock
Channel-unlock
Channel-sq_pi
Channel-sq_ci
Channel-sq_depth
Channel-cq_pi
Channel-cq_ci
Channel-cq_depth
buffer_channel
BufferChannel-init
BufferChannel-write
BufferChannel-write_notify
BufferChannel-nop
BufferChannel-submit
BufferChannel-drain
BufferChannel-try_drain
BufferChannel-read
BufferChannel-read_reduce
BufferChannel-write_reduce
BufferChannel-atomic_fetch_add
BufferChannel-atomic_cas
remote_ptr
remote_tensor
```
