//! Storage guarantees under damage, crashes, forks and misuse of paths.

mod chdir_overwrites_another_store;
mod compaction_hides_rot;
mod delete_crash_blocks_the_manager;
mod doc_id_forges_damage_proof;
mod fork_shares_the_log;
mod lost_manifest_wipes_the_store;
mod short_wal_header_reads_as_a_crash;
mod snapshot_inside_the_store_is_deleted;
mod sparse_rot_opens;
mod wal_seq_gap_is_accepted;
