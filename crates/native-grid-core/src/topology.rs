//! Pure-Rust graph topology utilities: connected components, iterative Tarjan bridge detection
//! (multi-edge safe), and 2-edge-connectivity preservation checks.

/// Count connected components of an undirected graph with `n` vertices and `edges`.
/// Returns `usize::MAX` if any endpoint is out of bounds.
pub fn connected_components(n: usize, edges: &[[usize; 2]]) -> usize {
    if n == 0 {
        return 0;
    }
    for &[a, b] in edges {
        if a >= n || b >= n {
            return usize::MAX;
        }
    }
    let mut deg = vec![0usize; n];
    for &[a, b] in edges {
        if a != b {
            deg[a] += 1;
            deg[b] += 1;
        }
    }
    let mut ptr = vec![0usize; n + 1];
    for i in 0..n {
        ptr[i + 1] = ptr[i] + deg[i];
    }
    let mut adj = vec![0usize; ptr[n]];
    let mut pos = ptr[..n].to_vec();
    for &[a, b] in edges {
        if a != b {
            adj[pos[a]] = b;
            pos[a] += 1;
            adj[pos[b]] = a;
            pos[b] += 1;
        }
    }
    let mut seen = vec![false; n];
    let mut stack = Vec::with_capacity(n);
    let mut comps = 0usize;
    for s in 0..n {
        if seen[s] {
            continue;
        }
        comps += 1;
        seen[s] = true;
        stack.push(s);
        while let Some(u) = stack.pop() {
            for &v in &adj[ptr[u]..ptr[u + 1]] {
                if !seen[v] {
                    seen[v] = true;
                    stack.push(v);
                }
            }
        }
    }
    comps
}

/// Count connected components considering only edges where `active_mask[e] != 0`.
pub fn connected_components_masked(n: usize, edges: &[[usize; 2]], active_mask: &[u8]) -> usize {
    if n == 0 {
        return 0;
    }
    if active_mask.len() != edges.len() {
        return usize::MAX;
    }
    let mut deg = vec![0usize; n];
    for (e, &[a, b]) in edges.iter().enumerate() {
        if a >= n || b >= n {
            return usize::MAX;
        }
        if active_mask[e] != 0 && a != b {
            deg[a] += 1;
            deg[b] += 1;
        }
    }
    let mut ptr = vec![0usize; n + 1];
    for i in 0..n {
        ptr[i + 1] = ptr[i] + deg[i];
    }
    let mut adj = vec![0usize; ptr[n]];
    let mut pos = ptr[..n].to_vec();
    for (e, &[a, b]) in edges.iter().enumerate() {
        if active_mask[e] != 0 && a != b {
            adj[pos[a]] = b;
            pos[a] += 1;
            adj[pos[b]] = a;
            pos[b] += 1;
        }
    }
    let mut seen = vec![false; n];
    let mut stack = Vec::with_capacity(n);
    let mut comps = 0usize;
    for s in 0..n {
        if seen[s] {
            continue;
        }
        comps += 1;
        seen[s] = true;
        stack.push(s);
        while let Some(u) = stack.pop() {
            for &v in &adj[ptr[u]..ptr[u + 1]] {
                if !seen[v] {
                    seen[v] = true;
                    stack.push(v);
                }
            }
        }
    }
    comps
}

/// Iterative Tarjan bridge-finding supporting multigraphs (parallel edges) in O(|V| + |E|).
///
/// If `active_mask` is `Some(mask)`, only edges with `mask[e] != 0` are included.
/// Returns a `Vec<bool>` of length `edges.len()` where `true` marks bridge edges whose
/// removal increases the number of connected components.
pub fn find_bridges(n: usize, edges: &[[usize; 2]], active_mask: Option<&[u8]>) -> Vec<bool> {
    let m = edges.len();
    let mut is_bridge = vec![false; m];
    if n == 0 || m == 0 {
        return is_bridge;
    }
    let mut deg = vec![0usize; n];
    for (e, &[u, v]) in edges.iter().enumerate() {
        if let Some(mask) = active_mask {
            if mask[e] == 0 {
                continue;
            }
        }
        if u < n && v < n && u != v {
            deg[u] += 1;
            deg[v] += 1;
        }
    }
    let mut ptr = vec![0usize; n + 1];
    for i in 0..n {
        ptr[i + 1] = ptr[i] + deg[i];
    }
    let mut adj: Vec<(usize, usize)> = vec![(0, 0); ptr[n]];
    let mut pos = ptr[..n].to_vec();
    for (e, &[u, v]) in edges.iter().enumerate() {
        if let Some(mask) = active_mask {
            if mask[e] == 0 {
                continue;
            }
        }
        if u < n && v < n && u != v {
            adj[pos[u]] = (v, e);
            pos[u] += 1;
            adj[pos[v]] = (u, e);
            pos[v] += 1;
        }
    }

    let mut disc = vec![u32::MAX; n];
    let mut low = vec![0u32; n];
    let mut timer = 0u32;
    let mut stack: Vec<(usize, usize, usize)> = Vec::with_capacity(n);

    for start in 0..n {
        if disc[start] != u32::MAX {
            continue;
        }
        disc[start] = timer;
        low[start] = timer;
        timer += 1;
        stack.push((start, usize::MAX, ptr[start]));
        while let Some((u, pe, idx)) = stack.last_mut() {
            let u_val = *u;
            let pe_val = *pe;
            let cur = *idx;
            if cur < ptr[u_val + 1] {
                *idx = cur + 1;
                let (v, e) = adj[cur];
                if e == pe_val {
                    continue;
                }
                if disc[v] == u32::MAX {
                    disc[v] = timer;
                    low[v] = timer;
                    timer += 1;
                    stack.push((v, e, ptr[v]));
                } else if disc[v] < low[u_val] {
                    low[u_val] = disc[v];
                }
            } else {
                stack.pop();
                if let Some(&(parent, _, _)) = stack.last() {
                    if low[u_val] < low[parent] {
                        low[parent] = low[u_val];
                    }
                    if low[u_val] > disc[parent] && pe_val < m {
                        is_bridge[pe_val] = true;
                    }
                }
            }
        }
    }
    is_bridge
}

/// Fast single-edge connectivity check: returns `true` iff graph remains 1-connected without `drop_edge`.
pub fn is_connected_without(n: usize, edges: &[[usize; 2]], drop_edge: usize) -> bool {
    let mut mask = vec![1u8; edges.len()];
    if drop_edge < mask.len() {
        mask[drop_edge] = 0;
    }
    connected_components_masked(n, edges, &mask) == 1
}

/// Return indices of edges that become NEW bridges when `open_edges` are opened
/// (i.e., bridges in `G \ open_edges` that were NOT bridges in `G_0`).
pub fn new_bridges_created(
    n: usize,
    edges: &[[usize; 2]],
    base_bridges: &[bool],
    open_edges: &[usize],
) -> Vec<usize> {
    let mut mask = vec![1u8; edges.len()];
    for &e in open_edges {
        if e < mask.len() {
            mask[e] = 0;
        }
    }
    let cur = find_bridges(n, edges, Some(&mask));
    let mut created = Vec::new();
    for (e, &is_b) in cur.iter().enumerate() {
        if is_b && e < base_bridges.len() && !base_bridges[e] {
            created.push(e);
        }
    }
    created
}
