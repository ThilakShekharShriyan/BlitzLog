//! Distributed mode with Raft consensus.
//!
//! This module provides distributed operation for BlitzLog using the Raft
//! consensus protocol. It enables:
//! - Leader election
//! - Log replication across nodes
//! - Consistency guarantees
//! - Automatic failover

use crate::storage::{LogEntry, LogStore};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use thiserror::Error;
use tokio::sync::{mpsc, oneshot};

/// Raft-related errors
#[derive(Error, Debug)]
pub enum RaftError {
    #[error("Not the leader")]
    NotLeader,
    #[error("No leader elected")]
    NoLeader,
    #[error("Node not found: {0}")]
    NodeNotFound(u64),
    #[error("Timeout waiting for consensus")]
    Timeout,
    #[error("Network error: {0}")]
    Network(String),
    #[error("Storage error: {0}")]
    Storage(String),
    #[error("Already a member")]
    AlreadyMember,
    #[error("Internal error: {0}")]
    Internal(String),
}

pub type Result<T> = std::result::Result<T, RaftError>;

/// Node state in the Raft cluster
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeState {
    Follower,
    Candidate,
    Leader,
}

/// A node in the Raft cluster
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaftNode {
    /// Unique node ID
    pub id: u64,
    /// Node address
    pub addr: SocketAddr,
    /// Is this the current leader?
    pub is_leader: bool,
}

/// Raft log entry (for replication)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaftLogEntry {
    /// Term when entry was created
    pub term: u64,
    /// Log index
    pub index: u64,
    /// Command to apply
    pub command: RaftCommand,
}

/// Commands that can be replicated
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RaftCommand {
    /// Write log entries
    Write { entries: Vec<LogEntry> },
    /// Seal current chunk
    Seal { chunk_id: u64 },
    /// Configuration change
    ConfigChange { change: ConfigChange },
    /// No-op (used for leader election)
    Noop,
}

/// Configuration changes
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ConfigChange {
    AddNode { id: u64, addr: SocketAddr },
    RemoveNode { id: u64 },
}

/// Raft RPC messages
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RaftMessage {
    /// Request vote from other nodes
    RequestVote {
        term: u64,
        candidate_id: u64,
        last_log_index: u64,
        last_log_term: u64,
    },
    /// Response to vote request
    RequestVoteResponse {
        term: u64,
        vote_granted: bool,
    },
    /// Append entries (heartbeat or replication)
    AppendEntries {
        term: u64,
        leader_id: u64,
        prev_log_index: u64,
        prev_log_term: u64,
        entries: Vec<RaftLogEntry>,
        leader_commit: u64,
    },
    /// Response to append entries
    AppendEntriesResponse {
        term: u64,
        success: bool,
        match_index: u64,
    },
    /// Install snapshot (for far-behind followers)
    InstallSnapshot {
        term: u64,
        leader_id: u64,
        last_included_index: u64,
        last_included_term: u64,
        offset: u64,
        data: Vec<u8>,
        done: bool,
    },
    /// Response to install snapshot
    InstallSnapshotResponse {
        term: u64,
    },
}

/// Persistent state (must be saved to stable storage)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistentState {
    /// Current term
    pub current_term: u64,
    /// Candidate ID we voted for in current term
    pub voted_for: Option<u64>,
    /// Raft log entries
    pub log: Vec<RaftLogEntry>,
}

impl Default for PersistentState {
    fn default() -> Self {
        Self {
            current_term: 0,
            voted_for: None,
            log: vec![RaftLogEntry {
                term: 0,
                index: 0,
                command: RaftCommand::Noop,
            }],
        }
    }
}

/// Volatile state on all servers
#[derive(Debug, Clone, Default)]
pub struct VolatileState {
    /// Index of highest log entry known to be committed
    pub commit_index: u64,
    /// Index of highest log entry applied to state machine
    pub last_applied: u64,
}

/// Volatile state on leaders
#[derive(Debug, Clone)]
pub struct LeaderState {
    /// For each server, index of next log entry to send
    pub next_index: HashMap<u64, u64>,
    /// For each server, index of highest log entry known to be replicated
    pub match_index: HashMap<u64, u64>,
}

impl LeaderState {
    fn new(nodes: &[u64], last_log_index: u64) -> Self {
        let mut next_index = HashMap::new();
        let mut match_index = HashMap::new();
        for &node_id in nodes {
            next_index.insert(node_id, last_log_index + 1);
            match_index.insert(node_id, 0);
        }
        Self {
            next_index,
            match_index,
        }
    }
}

/// Raft configuration
#[derive(Debug, Clone)]
pub struct RaftConfig {
    /// This node's ID
    pub node_id: u64,
    /// This node's address
    pub addr: SocketAddr,
    /// Election timeout range (min, max)
    pub election_timeout: (Duration, Duration),
    /// Heartbeat interval
    pub heartbeat_interval: Duration,
    /// Maximum entries per append
    pub max_entries_per_append: usize,
}

impl Default for RaftConfig {
    fn default() -> Self {
        Self {
            node_id: 1,
            addr: "127.0.0.1:5000".parse().unwrap(),
            election_timeout: (Duration::from_millis(150), Duration::from_millis(300)),
            heartbeat_interval: Duration::from_millis(50),
            max_entries_per_append: 100,
        }
    }
}

/// Trait for Raft network transport
#[async_trait::async_trait]
pub trait RaftTransport: Send + Sync {
    /// Send a message to a node
    async fn send(&self, node_id: u64, message: RaftMessage) -> Result<RaftMessage>;

    /// Broadcast a message to all nodes
    async fn broadcast(&self, message: RaftMessage) -> Vec<(u64, Result<RaftMessage>)>;
}

/// In-memory transport for testing
pub struct InMemoryTransport {
    nodes: Arc<RwLock<HashMap<u64, mpsc::Sender<(RaftMessage, oneshot::Sender<RaftMessage>)>>>>,
}

impl InMemoryTransport {
    pub fn new() -> Self {
        Self {
            nodes: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    pub fn register(
        &self,
        node_id: u64,
    ) -> mpsc::Receiver<(RaftMessage, oneshot::Sender<RaftMessage>)> {
        let (tx, rx) = mpsc::channel(100);
        self.nodes.write().insert(node_id, tx);
        rx
    }
}

impl Default for InMemoryTransport {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait::async_trait]
impl RaftTransport for InMemoryTransport {
    async fn send(&self, node_id: u64, message: RaftMessage) -> Result<RaftMessage> {
        let sender = {
            let nodes = self.nodes.read();
            nodes
                .get(&node_id)
                .cloned()
                .ok_or(RaftError::NodeNotFound(node_id))?
        };

        let (response_tx, response_rx) = oneshot::channel();
        sender
            .send((message, response_tx))
            .await
            .map_err(|_| RaftError::Network("Channel closed".to_string()))?;

        response_rx
            .await
            .map_err(|_| RaftError::Network("Response channel closed".to_string()))
    }

    async fn broadcast(&self, message: RaftMessage) -> Vec<(u64, Result<RaftMessage>)> {
        let node_ids: Vec<u64> = self.nodes.read().keys().cloned().collect();
        let mut results = Vec::new();

        for node_id in node_ids {
            let result = self.send(node_id, message.clone()).await;
            results.push((node_id, result));
        }

        results
    }
}

/// The main Raft consensus engine
pub struct RaftEngine {
    /// Configuration
    config: RaftConfig,
    /// Current state
    state: RwLock<NodeState>,
    /// Persistent state
    persistent: RwLock<PersistentState>,
    /// Volatile state
    volatile: RwLock<VolatileState>,
    /// Leader state (only valid when leader)
    leader_state: RwLock<Option<LeaderState>>,
    /// Known cluster members
    members: RwLock<HashMap<u64, RaftNode>>,
    /// Current leader ID
    current_leader: AtomicU64,
    /// Last heartbeat received
    last_heartbeat: RwLock<Instant>,
    /// Network transport
    transport: Arc<dyn RaftTransport>,
    /// State machine (log store)
    state_machine: Arc<RwLock<LogStore>>,
    /// Shutdown signal
    shutdown: AtomicU64,
}

impl RaftEngine {
    /// Create a new Raft engine
    pub fn new(
        config: RaftConfig,
        transport: Arc<dyn RaftTransport>,
        state_machine: Arc<RwLock<LogStore>>,
    ) -> Self {
        let mut members = HashMap::new();
        members.insert(
            config.node_id,
            RaftNode {
                id: config.node_id,
                addr: config.addr,
                is_leader: false,
            },
        );

        Self {
            config,
            state: RwLock::new(NodeState::Follower),
            persistent: RwLock::new(PersistentState::default()),
            volatile: RwLock::new(VolatileState::default()),
            leader_state: RwLock::new(None),
            members: RwLock::new(members),
            current_leader: AtomicU64::new(0),
            last_heartbeat: RwLock::new(Instant::now()),
            transport,
            state_machine,
            shutdown: AtomicU64::new(0),
        }
    }

    /// Get current node ID
    pub fn node_id(&self) -> u64 {
        self.config.node_id
    }

    /// Get current state
    pub fn node_state(&self) -> NodeState {
        *self.state.read()
    }

    /// Get current term
    pub fn current_term(&self) -> u64 {
        self.persistent.read().current_term
    }

    /// Get current leader
    pub fn leader_id(&self) -> Option<u64> {
        let id = self.current_leader.load(Ordering::SeqCst);
        if id == 0 {
            None
        } else {
            Some(id)
        }
    }

    /// Is this node the leader?
    pub fn is_leader(&self) -> bool {
        *self.state.read() == NodeState::Leader
    }

    /// Get cluster members
    pub fn members(&self) -> Vec<RaftNode> {
        self.members.read().values().cloned().collect()
    }

    /// Add a node to the cluster
    pub async fn add_node(&self, id: u64, addr: SocketAddr) -> Result<()> {
        if !self.is_leader() {
            return Err(RaftError::NotLeader);
        }

        if self.members.read().contains_key(&id) {
            return Err(RaftError::AlreadyMember);
        }

        // Append configuration change
        let command = RaftCommand::ConfigChange {
            change: ConfigChange::AddNode { id, addr },
        };
        self.propose(command).await
    }

    /// Remove a node from the cluster
    pub async fn remove_node(&self, id: u64) -> Result<()> {
        if !self.is_leader() {
            return Err(RaftError::NotLeader);
        }

        let command = RaftCommand::ConfigChange {
            change: ConfigChange::RemoveNode { id },
        };
        self.propose(command).await
    }

    /// Propose a command to the cluster
    pub async fn propose(&self, command: RaftCommand) -> Result<()> {
        if !self.is_leader() {
            return Err(RaftError::NotLeader);
        }

        // Append to log
        let entry = {
            let mut persistent = self.persistent.write();
            let index = persistent.log.last().map(|e| e.index).unwrap_or(0) + 1;
            let entry = RaftLogEntry {
                term: persistent.current_term,
                index,
                command,
            };
            persistent.log.push(entry.clone());
            entry
        };

        // Replicate to followers
        self.replicate_log().await?;

        Ok(())
    }

    /// Propose log writes
    pub async fn propose_write(&self, entries: Vec<LogEntry>) -> Result<()> {
        self.propose(RaftCommand::Write { entries }).await
    }

    /// Handle incoming Raft message
    pub async fn handle_message(&self, message: RaftMessage) -> RaftMessage {
        match message {
            RaftMessage::RequestVote {
                term,
                candidate_id,
                last_log_index,
                last_log_term,
            } => self.handle_request_vote(term, candidate_id, last_log_index, last_log_term),

            RaftMessage::AppendEntries {
                term,
                leader_id,
                prev_log_index,
                prev_log_term,
                entries,
                leader_commit,
            } => {
                self.handle_append_entries(
                    term,
                    leader_id,
                    prev_log_index,
                    prev_log_term,
                    entries,
                    leader_commit,
                )
                .await
            }

            RaftMessage::InstallSnapshot {
                term,
                leader_id,
                last_included_index,
                last_included_term,
                offset,
                data,
                done,
            } => RaftMessage::InstallSnapshotResponse { term },

            _ => RaftMessage::RequestVoteResponse {
                term: self.current_term(),
                vote_granted: false,
            },
        }
    }

    fn handle_request_vote(
        &self,
        term: u64,
        candidate_id: u64,
        last_log_index: u64,
        last_log_term: u64,
    ) -> RaftMessage {
        let mut persistent = self.persistent.write();
        let current_term = persistent.current_term;

        // If term is old, reject
        if term < current_term {
            return RaftMessage::RequestVoteResponse {
                term: current_term,
                vote_granted: false,
            };
        }

        // If newer term, update and convert to follower
        if term > current_term {
            persistent.current_term = term;
            persistent.voted_for = None;
            *self.state.write() = NodeState::Follower;
        }

        // Check if we can vote for this candidate
        let can_vote = persistent.voted_for.is_none() || persistent.voted_for == Some(candidate_id);

        // Check log is at least as up-to-date
        let our_last = persistent.log.last().unwrap();
        let log_ok = last_log_term > our_last.term
            || (last_log_term == our_last.term && last_log_index >= our_last.index);

        let vote_granted = can_vote && log_ok;
        if vote_granted {
            persistent.voted_for = Some(candidate_id);
            *self.last_heartbeat.write() = Instant::now();
        }

        RaftMessage::RequestVoteResponse {
            term: persistent.current_term,
            vote_granted,
        }
    }

    async fn handle_append_entries(
        &self,
        term: u64,
        leader_id: u64,
        prev_log_index: u64,
        prev_log_term: u64,
        entries: Vec<RaftLogEntry>,
        leader_commit: u64,
    ) -> RaftMessage {
        let mut persistent = self.persistent.write();
        let current_term = persistent.current_term;

        // If term is old, reject
        if term < current_term {
            return RaftMessage::AppendEntriesResponse {
                term: current_term,
                success: false,
                match_index: 0,
            };
        }

        // If newer term, update
        if term > current_term {
            persistent.current_term = term;
            persistent.voted_for = None;
        }

        // Recognize leader
        *self.state.write() = NodeState::Follower;
        self.current_leader.store(leader_id, Ordering::SeqCst);
        *self.last_heartbeat.write() = Instant::now();

        // Check prev log entry
        let prev_ok = if prev_log_index == 0 {
            true
        } else {
            persistent
                .log
                .get(prev_log_index as usize)
                .map(|e| e.term == prev_log_term)
                .unwrap_or(false)
        };

        if !prev_ok {
            return RaftMessage::AppendEntriesResponse {
                term: persistent.current_term,
                success: false,
                match_index: persistent.log.last().map(|e| e.index).unwrap_or(0),
            };
        }

        // Append new entries
        for entry in entries {
            let idx = entry.index as usize;
            if idx < persistent.log.len() {
                // Check for conflict
                if persistent.log[idx].term != entry.term {
                    // Delete conflicting entries
                    persistent.log.truncate(idx);
                    persistent.log.push(entry);
                }
            } else {
                persistent.log.push(entry);
            }
        }

        let match_index = persistent.log.last().map(|e| e.index).unwrap_or(0);

        // Update commit index
        drop(persistent);
        if leader_commit > self.volatile.read().commit_index {
            let new_commit = leader_commit.min(match_index);
            self.volatile.write().commit_index = new_commit;
            self.apply_committed_entries().await;
        }

        RaftMessage::AppendEntriesResponse {
            term: self.current_term(),
            success: true,
            match_index,
        }
    }

    async fn apply_committed_entries(&self) {
        let volatile = self.volatile.read();
        let last_applied = volatile.last_applied;
        let commit_index = volatile.commit_index;
        drop(volatile);

        if commit_index <= last_applied {
            return;
        }

        let entries: Vec<RaftLogEntry> = {
            let persistent = self.persistent.read();
            persistent
                .log
                .iter()
                .filter(|e| e.index > last_applied && e.index <= commit_index)
                .cloned()
                .collect()
        };

        for entry in entries {
            self.apply_command(&entry.command).await;
            self.volatile.write().last_applied = entry.index;
        }
    }

    async fn apply_command(&self, command: &RaftCommand) {
        match command {
            RaftCommand::Write { entries } => {
                let mut store = self.state_machine.write();
                for entry in entries {
                    store.write_entry(entry.clone());
                }
            }
            RaftCommand::Seal { chunk_id } => {
                let mut store = self.state_machine.write();
                store.flush();
            }
            RaftCommand::ConfigChange { change } => match change {
                ConfigChange::AddNode { id, addr } => {
                    self.members.write().insert(
                        *id,
                        RaftNode {
                            id: *id,
                            addr: *addr,
                            is_leader: false,
                        },
                    );
                }
                ConfigChange::RemoveNode { id } => {
                    self.members.write().remove(id);
                }
            },
            RaftCommand::Noop => {}
        }
    }

    async fn replicate_log(&self) -> Result<()> {
        let member_ids: Vec<u64> = self
            .members
            .read()
            .keys()
            .filter(|&&id| id != self.config.node_id)
            .cloned()
            .collect();

        if member_ids.is_empty() {
            // Single node cluster, commit immediately
            let last_index = self
                .persistent
                .read()
                .log
                .last()
                .map(|e| e.index)
                .unwrap_or(0);
            self.volatile.write().commit_index = last_index;
            self.apply_committed_entries().await;
            return Ok(());
        }

        // Send append entries to all followers
        for node_id in &member_ids {
            let _ = self.send_append_entries(*node_id).await;
        }

        // Update commit index based on match indices
        self.update_commit_index().await;

        Ok(())
    }

    async fn send_append_entries(&self, node_id: u64) -> Result<()> {
        let (next_index, entries, prev_log_index, prev_log_term, leader_commit) = {
            let leader_state = self.leader_state.read();
            let leader_state = leader_state.as_ref().ok_or(RaftError::NotLeader)?;

            let next_index = *leader_state.next_index.get(&node_id).unwrap_or(&1);

            let persistent = self.persistent.read();
            let entries: Vec<RaftLogEntry> = persistent
                .log
                .iter()
                .filter(|e| e.index >= next_index)
                .take(self.config.max_entries_per_append)
                .cloned()
                .collect();

            let prev_entry = persistent
                .log
                .iter()
                .find(|e| e.index == next_index - 1)
                .cloned();
            let prev_log_index = prev_entry.as_ref().map(|e| e.index).unwrap_or(0);
            let prev_log_term = prev_entry.as_ref().map(|e| e.term).unwrap_or(0);

            let leader_commit = self.volatile.read().commit_index;

            (
                next_index,
                entries,
                prev_log_index,
                prev_log_term,
                leader_commit,
            )
        };

        let message = RaftMessage::AppendEntries {
            term: self.current_term(),
            leader_id: self.config.node_id,
            prev_log_index,
            prev_log_term,
            entries: entries.clone(),
            leader_commit,
        };

        match self.transport.send(node_id, message).await {
            Ok(RaftMessage::AppendEntriesResponse {
                term,
                success,
                match_index,
            }) => {
                if term > self.current_term() {
                    // Step down
                    self.persistent.write().current_term = term;
                    *self.state.write() = NodeState::Follower;
                    *self.leader_state.write() = None;
                } else if success {
                    // Update match and next index
                    if let Some(leader_state) = self.leader_state.write().as_mut() {
                        leader_state.match_index.insert(node_id, match_index);
                        leader_state.next_index.insert(node_id, match_index + 1);
                    }
                } else {
                    // Decrement next index
                    if let Some(leader_state) = self.leader_state.write().as_mut() {
                        let next = leader_state
                            .next_index
                            .get(&node_id)
                            .copied()
                            .unwrap_or(1);
                        leader_state.next_index.insert(node_id, next.saturating_sub(1).max(1));
                    }
                }
            }
            _ => {}
        }

        Ok(())
    }

    async fn update_commit_index(&self) {
        let leader_state = self.leader_state.read();
        if leader_state.is_none() {
            return;
        }
        let leader_state = leader_state.as_ref().unwrap();

        let match_indices: Vec<u64> = leader_state.match_index.values().cloned().collect();
        if match_indices.is_empty() {
            return;
        }

        // Find the highest index replicated on a majority
        let mut sorted = match_indices.clone();
        sorted.sort_unstable();
        let majority_index = sorted[sorted.len() / 2];

        let current_term = self.current_term();
        let persistent = self.persistent.read();

        // Only commit if entry is from current term
        if let Some(entry) = persistent.log.iter().find(|e| e.index == majority_index) {
            if entry.term == current_term {
                drop(persistent);
                drop(leader_state);
                self.volatile.write().commit_index = majority_index;
                self.apply_committed_entries().await;
            }
        }
    }

    /// Start an election
    pub async fn start_election(&self) {
        // Become candidate
        *self.state.write() = NodeState::Candidate;

        let (term, last_log_index, last_log_term) = {
            let mut persistent = self.persistent.write();
            persistent.current_term += 1;
            persistent.voted_for = Some(self.config.node_id);

            let last = persistent.log.last().unwrap();
            (persistent.current_term, last.index, last.term)
        };

        // Vote for self
        let mut votes = 1;
        let members_count = self.members.read().len();
        let majority = members_count / 2 + 1;

        // Request votes from all other nodes
        let member_ids: Vec<u64> = self
            .members
            .read()
            .keys()
            .filter(|&&id| id != self.config.node_id)
            .cloned()
            .collect();

        for node_id in member_ids {
            let message = RaftMessage::RequestVote {
                term,
                candidate_id: self.config.node_id,
                last_log_index,
                last_log_term,
            };

            if let Ok(RaftMessage::RequestVoteResponse { term: resp_term, vote_granted }) =
                self.transport.send(node_id, message).await
            {
                if resp_term > term {
                    // Higher term, step down
                    self.persistent.write().current_term = resp_term;
                    *self.state.write() = NodeState::Follower;
                    return;
                }

                if vote_granted {
                    votes += 1;
                }
            }
        }

        // Check if we won
        if votes >= majority {
            self.become_leader().await;
        } else {
            *self.state.write() = NodeState::Follower;
        }
    }

    async fn become_leader(&self) {
        *self.state.write() = NodeState::Leader;
        self.current_leader
            .store(self.config.node_id, Ordering::SeqCst);

        // Initialize leader state
        let member_ids: Vec<u64> = self
            .members
            .read()
            .keys()
            .filter(|&&id| id != self.config.node_id)
            .cloned()
            .collect();

        let last_log_index = self
            .persistent
            .read()
            .log
            .last()
            .map(|e| e.index)
            .unwrap_or(0);

        *self.leader_state.write() = Some(LeaderState::new(&member_ids, last_log_index));

        // Update members
        {
            let mut members = self.members.write();
            if let Some(node) = members.get_mut(&self.config.node_id) {
                node.is_leader = true;
            }
        }

        // Append no-op entry to commit entries from previous terms
        let _ = self.propose(RaftCommand::Noop).await;
    }

    /// Shutdown the engine
    pub fn shutdown(&self) {
        self.shutdown.store(1, Ordering::SeqCst);
    }

    /// Check if shutdown was requested
    pub fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::SeqCst) != 0
    }
}

/// Raft cluster manager
pub struct RaftCluster {
    /// Raft engine
    engine: Arc<RaftEngine>,
    /// Shutdown handle
    shutdown_tx: Option<oneshot::Sender<()>>,
}

impl RaftCluster {
    /// Create a new Raft cluster node
    pub fn new(
        config: RaftConfig,
        transport: Arc<dyn RaftTransport>,
        state_machine: Arc<RwLock<LogStore>>,
    ) -> Self {
        let engine = Arc::new(RaftEngine::new(config, transport, state_machine));
        Self {
            engine,
            shutdown_tx: None,
        }
    }

    /// Get the Raft engine
    pub fn engine(&self) -> Arc<RaftEngine> {
        self.engine.clone()
    }

    /// Shutdown the cluster
    pub fn shutdown(&mut self) {
        self.engine.shutdown();
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_engine() -> RaftEngine {
        let config = RaftConfig::default();
        let transport = Arc::new(InMemoryTransport::new());
        let state_machine = Arc::new(RwLock::new(LogStore::new()));
        RaftEngine::new(config, transport, state_machine)
    }

    #[test]
    fn test_raft_engine_creation() {
        let engine = create_test_engine();
        assert_eq!(engine.node_id(), 1);
        assert_eq!(engine.node_state(), NodeState::Follower);
        assert_eq!(engine.current_term(), 0);
        assert!(!engine.is_leader());
    }

    #[test]
    fn test_persistent_state() {
        let state = PersistentState::default();
        assert_eq!(state.current_term, 0);
        assert!(state.voted_for.is_none());
        assert_eq!(state.log.len(), 1); // Initial no-op
    }

    #[test]
    fn test_request_vote_response() {
        let engine = create_test_engine();

        // Vote for a candidate with higher term
        let response = engine.handle_request_vote(1, 2, 0, 0);

        if let RaftMessage::RequestVoteResponse { term, vote_granted } = response {
            assert_eq!(term, 1);
            assert!(vote_granted);
        } else {
            panic!("Expected RequestVoteResponse");
        }

        // Already voted, should reject another candidate
        let response = engine.handle_request_vote(1, 3, 0, 0);

        if let RaftMessage::RequestVoteResponse { vote_granted, .. } = response {
            assert!(!vote_granted);
        } else {
            panic!("Expected RequestVoteResponse");
        }
    }

    #[tokio::test]
    async fn test_single_node_leader() {
        let engine = create_test_engine();

        // Single node should become leader immediately after election
        engine.start_election().await;

        assert!(engine.is_leader());
        assert_eq!(engine.leader_id(), Some(1));
    }

    #[tokio::test]
    async fn test_propose_write() {
        let engine = create_test_engine();
        engine.start_election().await;

        let entries = vec![LogEntry {
            timestamp: 1000,
            level: crate::codecs::LogLevel::Info,
            message_id: 1,
        }];

        let result = engine.propose_write(entries).await;
        assert!(result.is_ok());

        // Check log was appended
        let persistent = engine.persistent.read();
        assert!(persistent.log.len() >= 2); // Initial no-op + command
    }

    #[test]
    fn test_raft_log_entry_serialization() {
        let entry = RaftLogEntry {
            term: 1,
            index: 5,
            command: RaftCommand::Write {
                entries: vec![LogEntry {
                    timestamp: 1234,
                    level: crate::codecs::LogLevel::Error,
                    message_id: 42,
                }],
            },
        };

        let json = serde_json::to_string(&entry).unwrap();
        let restored: RaftLogEntry = serde_json::from_str(&json).unwrap();

        assert_eq!(restored.term, 1);
        assert_eq!(restored.index, 5);
    }

    #[test]
    fn test_leader_state() {
        let nodes = vec![2, 3, 4];
        let leader_state = LeaderState::new(&nodes, 10);

        for &node_id in &nodes {
            assert_eq!(leader_state.next_index.get(&node_id), Some(&11));
            assert_eq!(leader_state.match_index.get(&node_id), Some(&0));
        }
    }
}
