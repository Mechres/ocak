//! Linux hardware telemetry (amdgpu sysfs, /proc/meminfo, CPU features) and
//! the VRAM/power residency governor.
pub mod amdgpu;
pub mod governor;
pub use amdgpu::{cpu_info, discover_amd_gpu, host_memory, on_battery, physical_cores, CpuInfo, GpuDevice, GpuTelemetry, HostMemory};
pub use governor::{Admission, ModelResidencyState, ResidentModel, VramBudgetConfig, VramGovernor};
