//! Extension dispatch seam for Xbox hardware shims (`xg_xs`, `acphal`, `xapu`, `chad`, `xcrdapi`,
//! `d3d12_xs`, and extended `xmem` exports), keeping Wave 7C isolated from `resolver.rs`.

pub mod acphal;
pub mod acphal_heap;
pub mod acphal_xma;
pub mod chad;
pub mod d3d12_ext;
pub mod d3d12_ext_root;
pub(crate) mod dstorage_ext;
pub mod xapu;
pub mod xg_xs;
pub mod xg_xs_abi;
pub mod xmem_ext;

use crate::dstorage;

/// Resolves an extended Xbox hardware shim export by normalized DLL name (lowercase, no `.dll`)
/// and exact symbol name.
pub(crate) fn resolve_xbox_ext(norm_dll: &str, name: &str) -> Option<usize> {
    let addr = match norm_dll {
        "d3d12_xs" | "d3d12_x" | "d3d12" => match name {
            "D3D12ConfigureVirtualMemoryX" => {
                d3d12_ext::D3D12ConfigureVirtualMemoryX as *const () as usize
            }
            "D3D12SerializeRootSignature" => {
                d3d12_ext::D3D12SerializeRootSignature as *const () as usize
            }
            "D3D12SerializeVersionedRootSignature" => {
                d3d12_ext::D3D12SerializeVersionedRootSignature as *const () as usize
            }
            "D3D12CreateRootSignatureDeserializer" => {
                d3d12_ext::D3D12CreateRootSignatureDeserializer as *const () as usize
            }
            "IID_ID3D12Device" => (&raw const d3d12_ext::IID_ID3D12_DEVICE_DATA) as usize,
            _ => return None,
        },
        "xcrdapi" => match name {
            "DStorageGetFactory" => dstorage::DStorageGetFactory as *const () as usize,
            _ => return None,
        },
        "xg_xs" => match name {
            "XGCreateTextureComputer" => xg_xs::XGCreateTextureComputer as *const () as usize,
            "XGSuggestSwizzleMode" => xg_xs::XGSuggestSwizzleMode as *const () as usize,
            _ => return None,
        },
        "xmem" => match name {
            "XMemAllocDefault" => xmem_ext::XMemAllocDefault as *const () as usize,
            "XMemFreeDefault" => xmem_ext::XMemFreeDefault as *const () as usize,
            "XMemGetWorkingSetStatistics" => {
                xmem_ext::XMemGetWorkingSetStatistics as *const () as usize
            }
            "XMemIsToolsMemAvailable" => xmem_ext::XMemIsToolsMemAvailable as *const () as usize,
            "XMemMapPhysicalPagesScatter" => {
                xmem_ext::XMemMapPhysicalPagesScatter as *const () as usize
            }
            "XMemTransferMemory" => xmem_ext::XMemTransferMemory as *const () as usize,
            "XMemVirtualQuery" => xmem_ext::XMemVirtualQuery as *const () as usize,
            _ => return None,
        },
        "acphal" => match name {
            "AcpHalCreate" => acphal::AcpHalCreate as *const () as usize,
            "AcpHalAllocateShapeContexts" => {
                acphal::AcpHalAllocateShapeContexts as *const () as usize
            }
            "AcpHalReleaseShapeContexts" => {
                acphal::AcpHalReleaseShapeContexts as *const () as usize
            }
            "ApuCreateHeap" => acphal::ApuCreateHeap as *const () as usize,
            "ApuAlloc" => acphal::ApuAlloc as *const () as usize,
            "ApuFree" => acphal::ApuFree as *const () as usize,
            "ApuIsVirtualAddressValid" => acphal::ApuIsVirtualAddressValid as *const () as usize,
            "ApuMapVirtualAddress" => acphal::ApuMapVirtualAddress as *const () as usize,
            "ApuMapApuAddress" => acphal::ApuMapApuAddress as *const () as usize,
            _ => return None,
        },
        "xapu" => match name {
            "XApuConnect" => xapu::XApuConnect as *const () as usize,
            "XApuDisconnect" => xapu::XApuDisconnect as *const () as usize,
            "XApuEnqueueCommand" => xapu::XApuEnqueueCommand as *const () as usize,
            "XApuDequeueResult" => xapu::XApuDequeueResult as *const () as usize,
            "XApuGetResultCount" => xapu::XApuGetResultCount as *const () as usize,
            _ => return None,
        },
        "chad" => match name {
            "XDspConnectWithMaximumStreamLimit" => {
                chad::XDspConnectWithMaximumStreamLimit as *const () as usize
            }
            "XDspDisconnect" => chad::XDspDisconnect as *const () as usize,
            "XDspActivate" => chad::XDspActivate as *const () as usize,
            "XDspDeactivate" => chad::XDspDeactivate as *const () as usize,
            "XDspSubmitCommand" => chad::XDspSubmitCommand as *const () as usize,
            _ => return None,
        },
        _ => return None,
    };
    Some(addr)
}
