//! Dense handle newtypes, typed IR type system, and first-class Vulkan/SPIR-V memory semantics.

use smallvec::SmallVec;

macro_rules! define_id {
    ($name:ident, $doc:expr) => {
        #[doc = $doc]
        #[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
        #[repr(transparent)]
        pub struct $name(pub u32);

        impl $name {
            #[inline]
            pub const fn index(self) -> usize {
                self.0 as usize
            }

            #[inline]
            pub const fn raw(self) -> u32 {
                self.0
            }
        }
    };
}

define_id!(TypeId, "Dense arena index into `IrModule::types`.");
define_id!(ValueId, "Dense arena index into `IrModule::values`.");
define_id!(BlockId, "Dense arena index into `IrFunction::blocks`.");
define_id!(InstId, "Dense arena index into `IrFunction::insts`.");
define_id!(VarId, "Dense arena index into `IrModule::globals` or `IrFunction::local_vars`.");
define_id!(FuncId, "Dense arena index into `IrModule::functions`.");

/// SPIR-V addressing model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AddressingModel {
    #[default]
    Logical,
    PhysicalStorageBuffer64,
}

/// SPIR-V memory model (first-class IR property).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MemoryModel {
    #[default]
    Glsl450,
    /// `OpMemoryModel ... Vulkan` (`VulkanMemoryModel` + `VulkanMemoryModelDeviceScope`).
    Vulkan,
}

/// SPIR-V storage classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum StorageClass {
    UniformConstant,
    Input,
    Uniform,
    Output,
    Workgroup,
    Private,
    Function,
    PushConstant,
    Image,
    StorageBuffer,
    PhysicalStorageBuffer,
}

/// SPIR-V execution / memory scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum Scope {
    CrossDevice = 0,
    Device = 1,
    Workgroup = 2,
    Subgroup = 3,
    Invocation = 4,
    QueueFamily = 5,
}

impl Scope {
    #[inline]
    pub const fn to_word(self) -> u32 {
        self as u32
    }
}

/// SPIR-V memory semantics bitmask (used on barriers and atomics).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct MemorySemantics(pub u32);

impl MemorySemantics {
    pub const NONE: Self = Self(0x0000);
    pub const ACQUIRE: Self = Self(0x0002);
    pub const RELEASE: Self = Self(0x0004);
    pub const ACQUIRE_RELEASE: Self = Self(0x0008);
    pub const SEQUENTIALLY_CONSISTENT: Self = Self(0x0010);
    pub const UNIFORM_MEMORY: Self = Self(0x0040);
    pub const SUBGROUP_MEMORY: Self = Self(0x0080);
    pub const WORKGROUP_MEMORY: Self = Self(0x0100);
    pub const CROSS_WORKGROUP_MEMORY: Self = Self(0x0200);
    pub const ATOMIC_COUNTER_MEMORY: Self = Self(0x0400);
    pub const IMAGE_MEMORY: Self = Self(0x0800);
    pub const OUTPUT_MEMORY: Self = Self(0x1000);
    pub const MAKE_AVAILABLE: Self = Self(0x2000);
    pub const MAKE_VISIBLE: Self = Self(0x4000);
    pub const VOLATILE: Self = Self(0x8000);

    /// Standard VulkanMemoryModel coherent workgroup barrier semantics (`0x6948`):
    /// `AcquireRelease | UniformMemory | WorkgroupMemory | ImageMemory | MakeAvailable | MakeVisible`.
    pub const WORKGROUP_VMM_COHERENT: Self = Self(0x6948);

    /// Legacy GLSL450 workgroup barrier semantics (`0x0948`).
    pub const WORKGROUP_GLSL450: Self = Self(0x0948);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }
}

/// First-class memory access semantics attached to `Load` and `Store` instructions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MemoryAccess {
    pub volatile: bool,
    pub aligned: Option<u32>,
    pub nontemporal: bool,
    pub make_pointer_available: Option<Scope>,
    pub make_pointer_visible: Option<Scope>,
    pub non_private_pointer: bool,
}

impl MemoryAccess {
    pub const NONE: Self = Self {
        volatile: false,
        aligned: None,
        nontemporal: false,
        make_pointer_available: None,
        make_pointer_visible: None,
        non_private_pointer: false,
    };

    #[inline]
    pub const fn aligned(align: u32) -> Self {
        Self {
            aligned: Some(align),
            ..Self::NONE
        }
    }

    #[inline]
    pub const fn with_non_private(mut self) -> Self {
        self.non_private_pointer = true;
        self
    }

    #[inline]
    pub const fn with_make_available(mut self, scope: Scope) -> Self {
        self.make_pointer_available = Some(scope);
        self
    }

    #[inline]
    pub const fn with_make_visible(mut self, scope: Scope) -> Self {
        self.make_pointer_visible = Some(scope);
        self
    }

    #[inline]
    pub const fn uses_vulkan_memory_model(self) -> bool {
        self.non_private_pointer
            || self.make_pointer_available.is_some()
            || self.make_pointer_visible.is_some()
    }

    #[inline]
    pub const fn uses_device_scope(self) -> bool {
        matches!(self.make_pointer_available, Some(Scope::Device))
            || matches!(self.make_pointer_visible, Some(Scope::Device))
    }

    #[inline]
    pub const fn mask_bits(self) -> u32 {
        let mut bits = 0u32;
        if self.volatile {
            bits |= 0x01;
        }
        if self.aligned.is_some() {
            bits |= 0x02;
        }
        if self.nontemporal {
            bits |= 0x04;
        }
        if self.make_pointer_available.is_some() {
            bits |= 0x08;
        }
        if self.make_pointer_visible.is_some() {
            bits |= 0x10;
        }
        if self.non_private_pointer {
            bits |= 0x20;
        }
        bits
    }
}

/// First-class image operands attached to image sample/fetch/read/write/gather instructions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ImageOperands {
    pub bias: Option<ValueId>,
    pub lod: Option<ValueId>,
    pub grad: Option<(ValueId, ValueId)>,
    pub const_offset: Option<ValueId>,
    pub offset: Option<ValueId>,
    pub sample: Option<ValueId>,
    pub min_lod: Option<ValueId>,
    pub make_texel_available: Option<Scope>,
    pub make_texel_visible: Option<Scope>,
    pub non_private_texel: bool,
    pub volatile_texel: bool,
}

impl ImageOperands {
    pub const NONE: Self = Self {
        bias: None,
        lod: None,
        grad: None,
        const_offset: None,
        offset: None,
        sample: None,
        min_lod: None,
        make_texel_available: None,
        make_texel_visible: None,
        non_private_texel: false,
        volatile_texel: false,
    };

    #[inline]
    pub const fn uses_vulkan_memory_model(self) -> bool {
        self.non_private_texel
            || self.make_texel_available.is_some()
            || self.make_texel_visible.is_some()
            || self.volatile_texel
    }

    #[inline]
    pub const fn uses_device_scope(self) -> bool {
        matches!(self.make_texel_available, Some(Scope::Device))
            || matches!(self.make_texel_visible, Some(Scope::Device))
    }

    #[inline]
    pub const fn mask_bits(self) -> u32 {
        let mut bits = 0u32;
        if self.bias.is_some() {
            bits |= 0x0001;
        }
        if self.lod.is_some() {
            bits |= 0x0002;
        }
        if self.grad.is_some() {
            bits |= 0x0004;
        }
        if self.const_offset.is_some() {
            bits |= 0x0008;
        }
        if self.offset.is_some() {
            bits |= 0x0010;
        }
        if self.sample.is_some() {
            bits |= 0x0040;
        }
        if self.min_lod.is_some() {
            bits |= 0x0080;
        }
        if self.make_texel_available.is_some() {
            bits |= 0x0100;
        }
        if self.make_texel_visible.is_some() {
            bits |= 0x0200;
        }
        if self.non_private_texel {
            bits |= 0x0400;
        }
        if self.volatile_texel {
            bits |= 0x0800;
        }
        bits
    }
}

/// Image dimensionality.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageDim {
    Dim1D,
    Dim2D,
    Dim3D,
    Cube,
    Buffer,
}

/// SPIR-V storage image format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageFormat {
    Unknown,
    Rgba32f,
    Rgba16f,
    R32f,
    Rgba8,
    Rgba32i,
    R32i,
    Rgba32ui,
    R32ui,
    R64ui,
    R64i,
}

/// SPIR-V `OpTypeImage` descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageType {
    pub sampled_type: TypeId,
    pub dim: ImageDim,
    /// `0` = non-depth, `1` = depth, `2` = unknown.
    pub depth: u8,
    pub arrayed: bool,
    pub multisampled: bool,
    /// `0` = runtime/unknown, `1` = sampled, `2` = storage (read/write without sampler).
    pub sampled: u8,
    pub format: ImageFormat,
}

/// SPIR-V built-in decoration kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BuiltIn {
    Position,
    PointSize,
    ClipDistance,
    CullDistance,
    PrimitiveId,
    InvocationId,
    Layer,
    ViewportIndex,
    FragCoord,
    PointCoord,
    FrontFacing,
    SampleId,
    SamplePosition,
    SampleMask,
    FragDepth,
    HelperInvocation,
    NumWorkgroups,
    WorkgroupSize,
    WorkgroupId,
    LocalInvocationId,
    GlobalInvocationId,
    LocalInvocationIndex,
    SubgroupSize,
    NumSubgroups,
    SubgroupId,
    SubgroupLocalInvocationId,
    VertexIndex,
    InstanceIndex,
    SubgroupEqMask,
    SubgroupGeMask,
    SubgroupGtMask,
    SubgroupLeMask,
    SubgroupLtMask,
    BaseVertex,
    BaseInstance,
    DrawIndex,
    BaryCoordKHR,
    BaryCoordNoPerspKHR,
    PrimitivePointIndicesEXT,
    PrimitiveLineIndicesEXT,
    PrimitiveTriangleIndicesEXT,
    CullPrimitiveEXT,
}

/// SPIR-V execution modes (note: `ContractionOff` is intentionally absent — illegal in Vulkan!).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExecutionMode {
    OriginUpperLeft,
    EarlyFragmentTests,
    DepthReplacing,
    PostDepthCoverage,
    LocalSize(u32, u32, u32),
    Triangles,
    OutputVertices(u32),
    OutputPoints,
    OutputTriangleStrip,
    OutputLinesEXT,
    OutputPrimitivesEXT(u32),
    OutputTrianglesEXT,
    DenormPreserve(u32),
    DenormFlushToZero(u32),
    SignedZeroInfNanPreserve(u32),
}

/// Struct member descriptor with optional layout and interface decorations.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StructMember {
    pub ty: TypeId,
    pub name: Option<String>,
    pub offset: Option<u32>,
    pub builtin: Option<BuiltIn>,
    pub per_primitive: bool,
    pub non_writable: bool,
    pub flat: bool,
}

impl StructMember {
    pub fn plain(ty: TypeId) -> Self {
        Self {
            ty,
            name: None,
            offset: None,
            builtin: None,
            per_primitive: false,
            non_writable: false,
            flat: false,
        }
    }

    pub fn with_offset(ty: TypeId, offset: u32) -> Self {
        Self {
            offset: Some(offset),
            ..Self::plain(ty)
        }
    }

    pub fn with_builtin(ty: TypeId, builtin: BuiltIn) -> Self {
        Self {
            builtin: Some(builtin),
            ..Self::plain(ty)
        }
    }
}

/// SPIR-V struct type descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StructType {
    pub name: Option<String>,
    pub members: SmallVec<[StructMember; 4]>,
    pub is_block: bool,
}

/// Core typed IR type representation stored flat in `IrModule::types`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum IrType {
    Void,
    Bool,
    /// Integer scalar (`width` in `{8, 16, 32, 64}`).
    Int {
        width: u8,
        signed: bool,
    },
    /// IEEE floating-point scalar (`width` in `{16, 32, 64}`).
    Float {
        width: u8,
    },
    /// Vector of scalar `elem` with `len` in `2..=4`.
    Vec {
        elem: TypeId,
        len: u8,
    },
    /// Fixed-length array with constant integer `len` value and optional `ArrayStride`.
    Array {
        elem: TypeId,
        len: ValueId,
        stride: Option<u32>,
    },
    /// Unsized runtime array (e.g. bindless descriptor arrays or SSBO trailing members).
    RuntimeArray {
        elem: TypeId,
        stride: Option<u32>,
    },
    Struct(StructType),
    Pointer {
        storage_class: StorageClass,
        pointee: TypeId,
        stride: Option<u32>,
    },
    Image(ImageType),
    Sampler,
    SampledImage {
        image: TypeId,
    },
    Function {
        ret: TypeId,
        params: SmallVec<[TypeId; 4]>,
    },
}

impl IrType {
    pub const I8: Self = Self::Int {
        width: 8,
        signed: true,
    };
    pub const U8: Self = Self::Int {
        width: 8,
        signed: false,
    };
    pub const I16: Self = Self::Int {
        width: 16,
        signed: true,
    };
    pub const U16: Self = Self::Int {
        width: 16,
        signed: false,
    };
    pub const I32: Self = Self::Int {
        width: 32,
        signed: true,
    };
    pub const U32: Self = Self::Int {
        width: 32,
        signed: false,
    };
    pub const I64: Self = Self::Int {
        width: 64,
        signed: true,
    };
    pub const U64: Self = Self::Int {
        width: 64,
        signed: false,
    };
    pub const F16: Self = Self::Float { width: 16 };
    pub const F32: Self = Self::Float { width: 32 };
    pub const F64: Self = Self::Float { width: 64 };

    #[inline]
    pub const fn is_int_scalar(&self) -> bool {
        matches!(self, Self::Int { .. })
    }

    #[inline]
    pub const fn is_float_scalar(&self) -> bool {
        matches!(self, Self::Float { .. })
    }

    #[inline]
    pub const fn scalar_bit_width(&self) -> Option<u32> {
        match self {
            Self::Int { width, .. } | Self::Float { width } => Some(*width as u32),
            Self::Pointer {
                storage_class: StorageClass::PhysicalStorageBuffer,
                ..
            } => Some(64),
            _ => None,
        }
    }
}

/// Group non-uniform reduction/scan operation kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GroupOperation {
    Reduce = 0,
    InclusiveScan = 1,
    ExclusiveScan = 2,
}

impl GroupOperation {
    #[inline]
    pub const fn to_word(self) -> u32 {
        self as u32
    }
}

/// Structured selection merge hint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SelectionControl {
    #[default]
    None = 0,
    Flatten = 1,
    DontFlatten = 2,
}

/// Structured loop merge hint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum LoopControl {
    #[default]
    None = 0,
    Unroll = 1,
    DontUnroll = 2,
}

/// GLSL.std.450 extended instruction opcodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GlslOp {
    Round = 1,
    RoundEven = 2,
    Trunc = 3,
    FAbs = 4,
    SAbs = 5,
    FSign = 6,
    SSign = 7,
    Floor = 8,
    Ceil = 9,
    Fract = 10,
    Sin = 13,
    Cos = 14,
    Exp2 = 29,
    Log2 = 30,
    Sqrt = 31,
    InverseSqrt = 32,
    FMin = 37,
    UMin = 38,
    SMin = 39,
    FMax = 40,
    UMax = 41,
    SMax = 42,
    FClamp = 43,
    UClamp = 44,
    SClamp = 45,
    FMix = 46,
    Fma = 50,
    FrexpStruct = 52,
    PackHalf2x16 = 58,
    PackDouble2x32 = 59,
    UnpackHalf2x16 = 62,
    UnpackDouble2x32 = 65,
    FindILsb = 73,
    FindSMsb = 74,
    FindUMsb = 75,
    NMin = 79,
    NMax = 80,
    NClamp = 81,
}

impl GlslOp {
    #[inline]
    pub const fn to_word(self) -> u32 {
        self as u32
    }
}
