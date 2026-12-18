//! Tests for layered metadata indexes against a flat index.

use serde_json::{Value, json};

use crate::filter::FilterExpr;

use super::*;

    fn flat(payloads: &[Option<Value>]) -> MetadataIndex {
        let mut m = MetadataIndex::new();
        m.create_empty_field("tag".into(), FieldIndexType::Keyword);
        m.create_empty_field("n".into(), FieldIndexType::Integer);
        for (s, p) in payloads.iter().enumerate() {
            if let Some(p) = p {
                m.insert_slot(s, p);
            }
        }
        m
    }

    /// Layered and flat indexes over the same payloads answer every filter alike.
    fn same(l: &MetaLayers, payloads: &[Option<Value>]) {
        let f = flat(payloads);
        assert_eq!(l.live_slots_vec(), f.live_slots_vec());
        for j in [
            r#"{"op":"eq","key":"tag","value":"a"}"#,
            r#"{"op":"ne","key":"tag","value":"a"}"#,
            r#"{"op":"gte","key":"n","value":2}"#,
            r#"{"op":"not","filter":{"op":"lt","key":"n","value":3}}"#,
        ] {
            let e = FilterExpr::from_json(j).unwrap();
            let (a, b) = (l.evaluate(&e), f.evaluate(&e));
            assert_eq!((a.definite, a.uncertain), (b.definite, b.uncertain), "{j}");
        }
    }

    /// Writes to a shared Main land in the Delta, a write during a fold hides the frozen layer,
    /// and a fold installs an index equal to the flat one (or gives up after a reset).
    #[test]
    fn layers_mask_fold_and_give_up() {
        let p = |t: &str, n: i64| Some(json!({"tag": t, "n": n}));
        let mut payloads = vec![p("a", 1), p("b", 2), p("a", 3)];
        let mut l = MetaLayers::from_main(flat(&payloads));
        let reader = l.clone();
        let write = |l: &mut MetaLayers, payloads: &mut Vec<Option<Value>>, s: usize, v| {
            match (payloads.get(s).cloned().flatten(), &v) {
                (Some(old), Some(new)) => l.update_slot(s, &old, new),
                (Some(old), None) => l.remove_slot(s, Some(&old)),
                (None, Some(new)) => l.insert_slot(s, new),
                (None, None) => {}
            }
            if s >= payloads.len() {
                payloads.resize(s + 1, None);
            }
            payloads[s] = v;
        };
        write(&mut l, &mut payloads, 0, p("b", 5));
        write(&mut l, &mut payloads, 1, None);
        write(&mut l, &mut payloads, 3, p("a", 2));
        same(&l, &payloads);
        assert!(l.freeze());
        let fold = l.build_next_main();
        // A second freeze keeps the frozen layer of the fold in progress.
        assert!(l.freeze() && l.frozen.len == 3);
        write(&mut l, &mut payloads, 0, p("a", 0));
        write(&mut l, &mut payloads, 3, None);
        write(&mut l, &mut payloads, 2, p("c", 9));
        write(&mut l, &mut payloads, 4, p("a", 4));
        write(&mut l, &mut payloads, 6, None);
        same(&l, &payloads);
        assert!(l.install_main(fold));
        same(&l, &payloads);
        same(&reader, &[p("a", 1), p("b", 2), p("a", 3)]);
        // A field change during a fold flattens the layers; the fold gives up.
        let _shared = l.clone();
        write(&mut l, &mut payloads, 4, p("d", 1));
        assert!(l.freeze());
        let fold = l.build_next_main();
        assert!(!l.drop_field("missing"));
        assert!(!l.install_main(fold));
        assert_eq!(l.delta_len(), 0);
        same(&l, &payloads);
        l.clear_data();
        assert!(!l.freeze());
        assert!(l.live_slots_vec().is_empty());
    }
