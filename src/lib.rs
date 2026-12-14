#![forbid(unsafe_code)]

mod class;
mod codec;
mod gateway;
mod resolve;
mod route;
mod state;
mod view;

pub use tc_collection::{
    tensor::{AxisRange, Range, Tensor, TensorReduceResult},
    Collection,
};
pub use tc_value::class::{Class, NativeClass};

pub use self::class::{
    validate_classes, ClassDef, ClassError, ClassInstance, Object, MAX_INHERITANCE_DEPTH,
};
pub use self::codec::{
    BTreeType, CollectionType, ObjectType, StateDecoder, StateType, TableType, TensorType,
    decode_state, finish_state_tag, read_state,
};
pub use self::gateway::{Gateway, OpExecutor};
pub use self::resolve::{resolve_ref, resolve_scalar as resolve};
pub use self::route::route_scalar;
pub use self::state::State;
pub use self::view::{ObjectView, StateView};
