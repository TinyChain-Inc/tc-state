use std::collections::BTreeMap;

use async_hash::{Digest, Hash as AsyncHash};
use bytes::Bytes;
use futures::{stream, TryStreamExt};
use pathlink::{label, path_label, Link, PathLabel};
use tc_ir::{Id, Map, Scalar, Typed};
use tc_value::Value;

use super::{validate_classes, ClassDef, ClassError, MAX_INHERITANCE_DEPTH};
use crate::StateType;

fn id(value: &str) -> Id {
    value.parse().expect("Id")
}

fn scalar(value: u64) -> Scalar {
    Scalar::from(Value::from(value))
}

fn class_link(name: &str) -> Link {
    const PREFIX: PathLabel = path_label(&["class", "example-devco"]);

    Link::from(PREFIX).append(id(name)).append(label("1.0.0"))
}

fn class(name: &str, parent: Link, members: &[(&str, Scalar)]) -> ClassDef {
    let prototype = members
        .iter()
        .cloned()
        .map(|(name, value)| (id(name), value))
        .collect();

    ClassDef::new(class_link(name), parent, prototype)
}

#[test]
fn validation_accepts_same_kind_override_and_rejects_kind_change() {
    let base = class("base", tc_ir::SCALAR_TUPLE.into(), &[("x", scalar(1))]);

    let mut classes = BTreeMap::from([(class_link("base"), base)]);
    let valid = class("valid", class_link("base"), &[("x", scalar(2))]);

    classes.insert(valid.identity().clone(), valid);
    validate_classes(&classes, [class_link("valid")]).expect("same-kind override");

    let invalid = class(
        "invalid",
        class_link("base"),
        &[(
            "x",
            Scalar::Op(tc_ir::OpDef::Post(vec![(id("result"), Scalar::default())])),
        )],
    );

    classes.insert(invalid.identity().clone(), invalid);
    assert!(matches!(
        validate_classes(&classes, [class_link("invalid")]),
        Err(ClassError::UnsupportedOverride { member }) if member == id("x")
    ));
}

#[test]
fn batch_validation_accepts_inherited_prototypes() {
    let base_id = class_link("base");
    let derived_id = class_link("derived");

    let base = ClassDef::new(
        base_id.clone(),
        tc_ir::SCALAR_TUPLE.into(),
        [(id("value"), scalar(1))].into_iter().collect(),
    );

    let derived = ClassDef::new(derived_id.clone(), base_id.clone(), Map::new());

    let classes = [(base_id, base), (derived_id.clone(), derived)]
        .into_iter()
        .collect();

    validate_classes(&classes, [derived_id]).expect("valid inherited prototype");
}

#[tokio::test]
async fn class_codec_is_symmetric_and_derives_the_digest() {
    let identity = class_link("vector");
    let parent = tc_ir::SCALAR_TUPLE.into();
    let prototype: Map<Scalar> = [(id("dimensions"), scalar(3))].into_iter().collect();
    let definition = ClassDef::new(identity, parent, prototype);
    let mut previous_digest = async_hash::Sha256::new();
    previous_digest.update(AsyncHash::<async_hash::Sha256>::hash(StateType::Tuple));
    previous_digest.update(AsyncHash::<async_hash::Sha256>::hash(Typed(
        definition.prototype(),
    )));

    assert_eq!(
        definition.digest().as_slice(),
        previous_digest.finalize().as_slice()
    );

    let encoded = destream_json::encode(definition.clone()).expect("encode");
    let decoded: ClassDef = destream_json::try_decode((), encoded)
        .await
        .expect("decode");

    assert_eq!(decoded, definition);
    assert_eq!(decoded.extends(), &Link::from(tc_ir::SCALAR_TUPLE));

    let borrowed = destream_json::encode(&definition)
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap()
        .concat();

    let owned = destream_json::encode(definition.clone())
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap()
        .concat();

    let identity = definition.identity();
    let parent = definition.extends();
    let wire = format!(r#"["{identity}",{{"{parent}":{{"dimensions":3}}}}]"#);
    assert_eq!(borrowed, wire.as_bytes());
    assert_eq!(owned, wire.as_bytes());

    for invalid in [
        format!(r#"["{identity}"]"#),
        format!(r#"["{identity}",{{}}]"#),
        format!(r#"["{identity}",{{"{parent}":[]}}]"#),
        format!(r#"["{identity}",{{"{parent}":{{}},"{parent}":{{}}}}]"#),
        format!(r#"["{identity}",{{"{parent}":{{}}}},null]"#),
    ] {
        let source = stream::iter([Bytes::from(invalid)]);
        assert!(destream_json::decode::<_, ClassDef>((), source)
            .await
            .is_err());
    }
}

#[test]
fn batch_depth_includes_the_cached_ancestor_chain() {
    let mut classes = BTreeMap::new();
    let mut roots = Vec::new();
    let mut parent = tc_ir::SCALAR_TUPLE.into();
    for depth in 0..=MAX_INHERITANCE_DEPTH {
        let definition = class(&format!("depth{depth}"), parent, &[]);
        let identity = definition.identity().clone();
        roots.push(identity.clone());
        classes.insert(identity.clone(), definition);
        parent = identity;
    }

    validate_classes(&classes, roots[..MAX_INHERITANCE_DEPTH].iter().cloned()).unwrap();
    for roots in [roots.clone(), roots.into_iter().rev().collect()] {
        assert!(matches!(
            validate_classes(&classes, roots),
            Err(ClassError::InheritanceDepthExceeded {
                limit: MAX_INHERITANCE_DEPTH
            })
        ));
    }
}

#[test]
fn class_hash_includes_identity_and_leaves_typing_to_the_definition_digest() {
    let member = |identity, value| {
        ClassDef::new(
            identity,
            tc_ir::SCALAR_TUPLE.into(),
            [(id("member"), Scalar::Tuple(vec![Scalar::from(value)]))]
                .into_iter()
                .collect(),
        )
    };

    let bytes = member(class_link("vector"), Value::from(b"text".to_vec()));
    let text = member(class_link("vector"), Value::from("text"));
    let other = member(class_link("other"), Value::from("text"));

    let hash = AsyncHash::<async_hash::Sha256>::hash;
    assert_eq!(hash(&bytes), hash(&text));
    assert_ne!(hash(&text), hash(&other));
    assert_ne!(bytes.digest(), text.digest());
    assert_eq!(text.digest(), other.digest());
}

#[tokio::test]
async fn application_definition_round_trips_and_rejects_metadata() {
    let parent = Link::new(
        "https://example.com".parse().unwrap(),
        class_link("base").into_path(),
    );

    for fixture in [
        Bytes::from_static(include_bytes!("../../fixtures/class_definition.json")),
        Bytes::from(format!(r#"{{"parent":"{parent}","prototype":{{}}}}"#)),
    ] {
        let identity = class_link("vector");
        let definition: Scalar = destream_json::decode((), stream::iter([fixture]))
            .await
            .expect("decode Class definition");

        let class =
            ClassDef::from_definition(identity.clone(), definition).expect("Class definition");

        let encoded = destream_json::encode(class.definition()).expect("encode Class definition");
        let decoded = destream_json::try_decode((), encoded)
            .await
            .expect("decode Class definition");

        assert_eq!(ClassDef::from_definition(identity, decoded).unwrap(), class);
    }

    let invalid = stream::iter([Bytes::from_static(include_bytes!(
        "../../fixtures/class_definition_invalid.json"
    ))]);

    let definition = destream_json::decode((), invalid).await.unwrap();
    assert!(matches!(
        ClassDef::from_definition(class_link("vector"), definition),
        Err(ClassError::MalformedDefinition(_))
    ));
}
