//! Documents inserted by the published `rig-ultrafine` 0.3.2, migrated, and read and replaced by
//! the current adapter.

use futures::stream;
use rig_core::Embed;
use rig_core::driver::{DynModel, Exchange, Local, Model, Opened, Opening, Step, Transport};
use rig_core::embeddings::{Embedding, EmbeddingResponse};
use rig_core::operation::Embedding as EmbeddingOp;
use rig_core::vector_store::request::VectorSearchRequest;
use rig_core::vector_store::{InsertDocuments, VectorStoreIndex};
use serde::{Deserialize, Serialize};
use ultrafine_migrate::{Options, migrate};
use ultrafine_vec::VerifiedStore;

/// Refuses any key the user did not store.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Embed)]
#[serde(deny_unknown_fields)]
struct Doc {
    id: String,
    #[embed]
    text: String,
}

fn doc(id: &str, text: &str) -> Doc {
    Doc {
        id: id.into(),
        text: text.into(),
    }
}

/// One axis per first letter.
fn embed(text: &str) -> Embedding {
    let mut vec = vec![0.0; 26];
    vec[usize::from(text.as_bytes()[0] - b'a')] = 1.0;
    Embedding {
        document: text.to_owned(),
        vec,
    }
}

#[derive(Clone)]
struct Letters;

impl Transport<Local<EmbeddingOp>> for Letters {
    fn send(&self, texts: Vec<String>, _exchange: Exchange) -> Opening<Step<EmbeddingOp>> {
        Opening::new(async move {
            let out = texts.iter().map(|t| embed(t)).collect();
            Ok(Opened::new(stream::iter([Ok(Step::End(
                EmbeddingResponse::new(out),
            ))])))
        })
    }
}

fn model() -> DynModel<EmbeddingOp> {
    Model::new(Local::<EmbeddingOp>::new("letters"), Letters).erase()
}

#[tokio::test]
async fn documents_keep_their_ids_and_shape() {
    let tmp = tempfile::tempdir().unwrap();
    let (src, dst) = (tmp.path().join("old"), tmp.path().join("new"));
    let old = rig_ultrafine_v1::UltrafineVectorStore::open_or_create(
        "rig",
        &src,
        ultrafine_vec_v1::Metric::Cosine,
        true,
        true,
        None,
        model(),
    )
    .unwrap();
    let docs = [doc("first", "alpha"), doc("7", "beta")];
    old.insert_documents(vec![
        (docs[0].clone(), vec![embed("alpha"), embed("zeta")]),
        (docs[1].clone(), vec![embed("beta")]),
    ])
    .await
    .unwrap();
    drop(old);

    let report = migrate(&src, &dst, &Options::default()).unwrap();
    assert_eq!((report.records, report.renamed), (3, 3));

    let new =
        rig_ultrafine::UltrafineVectorStore::load(VerifiedStore::options(), &dst, model()).unwrap();
    let top = async |query: &str| {
        let req = VectorSearchRequest::builder()
            .query(query)
            .samples(1)
            .build();
        let hit = new.top_n::<Doc>(req).await.unwrap().remove(0);
        (hit.id, hit.document)
    };
    assert_eq!(top("alpha").await, ("first".into(), docs[0].clone()));
    assert_eq!(top("zeta").await, ("first".into(), docs[0].clone()));
    assert_eq!(top("beta").await, ("7".into(), docs[1].clone()));

    // The new adapter finds the migrated records of a document and replaces all of them.
    let changed = doc("first", "gamma");
    new.insert_documents(vec![(changed.clone(), vec![embed("gamma")])])
        .await
        .unwrap();
    assert_eq!(new.store().len(), 2);
    assert_eq!(top("gamma").await, ("first".into(), changed));
}

#[derive(Debug, Deserialize, PartialEq)]
struct Wrapped {
    value: String,
}

/// 0.3.2 stored a plain string as the whole payload.
#[tokio::test]
async fn string_documents_are_read_from_the_value_field() {
    let tmp = tempfile::tempdir().unwrap();
    let (src, dst) = (tmp.path().join("old"), tmp.path().join("new"));
    let old = rig_ultrafine_v1::UltrafineVectorStore::open_or_create(
        "rig",
        &src,
        ultrafine_vec_v1::Metric::Cosine,
        true,
        true,
        None,
        model(),
    )
    .unwrap();
    old.insert_documents(vec![("alpha".to_owned(), vec![embed("alpha")])])
        .await
        .unwrap();
    drop(old);

    let report = migrate(&src, &dst, &Options::default()).unwrap();
    assert_eq!((report.records, report.wrapped), (1, 1));
    let new =
        rig_ultrafine::UltrafineVectorStore::load(VerifiedStore::options(), &dst, model()).unwrap();
    let req = VectorSearchRequest::builder()
        .query("alpha")
        .samples(1)
        .build();
    let hits = new.top_n::<Wrapped>(req).await.unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].document.value, "alpha");
}
