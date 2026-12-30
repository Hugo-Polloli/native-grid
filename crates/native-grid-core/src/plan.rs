//! Shared immutable `Arc<SymbolicPlan>`, FIFO-bucketed greedy min-fill + etree postordering,
//! strict subset supernode amalgamation, and sparse scalar SPD LDL^T solver.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::sync::Arc;

/// Compact supernode descriptor for 4x4 block-sparse LDL^T factorization.
#[derive(Copy, Clone, Debug)]
pub struct Supernode {
    pub k0: u32,
    pub width: u32,
    pub row_start: u32,
    pub row_len: u32,
    pub upd_start: u32,
}

/// Immutable, thread-safe symbolic factorization pattern shared via `Arc<SymbolicPlan>`
/// across single-period AC-OPF, Batched SIMD N-1, SCOPF, and OTS with zero rebuild.
#[derive(Clone, Debug)]
pub struct SymbolicPlan {
    pub n: usize,
    pub m: usize,
    pub m_uniq: usize,
    pub total_blocks: usize,
    pub max_deg: usize,
    pub max_sn_w: usize,
    pub col_diag: Vec<u32>,
    pub col_row_ptr: Vec<u32>,
    pub row_idx: Vec<u32>,
    pub supernodes: Vec<Supernode>,
    pub sn_rows: Vec<u32>,
    pub sn_upd: Vec<u32>,
    pub orig_u: Vec<u32>,
    pub orig_v: Vec<u32>,
    pub orig_edge_blk: Vec<u32>,
    pub branch_orig: Vec<u32>,
    pub branch_flip: Vec<u8>,
    pub bus_orig_ptr: Vec<u32>,
    pub bus_orig_idx: Vec<u32>,
}

/// FIFO-bucketed greedy min-fill ordering with degree-1 peeling, triangle tracking,
/// and `sub_size`-sorted elimination-tree postorder (O(n log n) typical).
/// Returns `rank[orig_bus] = eliminated_position`.
pub fn fast_min_fill_and_postorder(n: usize, edges: &[[usize; 2]]) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    for &[a, b] in edges {
        if a < n && b < n && a != b {
            adj[a].push(b as u32);
            adj[b].push(a as u32);
        }
    }
    for row in &mut adj {
        row.sort_unstable();
        row.dedup();
    }
    let mut orig_edges: Vec<(u32, u32)> = Vec::with_capacity(edges.len());
    for (u, row) in adj.iter().enumerate() {
        for &v in row {
            if (u as u32) < v {
                orig_edges.push((u as u32, v));
            }
        }
    }

    let mut rank0 = vec![usize::MAX; n];
    let mut next_k = 0usize;

    // Degree-0 / degree-1 peeling (zero fill-in).
    let mut q1 = VecDeque::with_capacity(n);
    let mut in_q = vec![false; n];
    for i in 0..n {
        if adj[i].len() <= 1 {
            q1.push_back(i as u32);
            in_q[i] = true;
        }
    }
    while let Some(v_u32) = q1.pop_front() {
        let v = v_u32 as usize;
        if rank0[v] != usize::MAX {
            continue;
        }
        rank0[v] = next_k;
        next_k += 1;
        let nbrs = std::mem::take(&mut adj[v]);
        for &u_u32 in &nbrs {
            let u = u_u32 as usize;
            let row = &mut adj[u];
            if let Some(pos) = row.iter().position(|&x| x == v_u32) {
                row.swap_remove(pos);
            }
            if row.len() <= 1 && !in_q[u] && rank0[u] == usize::MAX {
                in_q[u] = true;
                q1.push_back(u_u32);
            }
        }
    }

    let rem_nodes: Vec<usize> = (0..n).filter(|&i| rank0[i] == usize::MAX).collect();
    let m_rem = rem_nodes.len();
    if m_rem > 0 {
        let mut g2l = vec![u32::MAX; n];
        for (li, &gi) in rem_nodes.iter().enumerate() {
            g2l[gi] = li as u32;
        }
        let mut ladj: Vec<Vec<u32>> = vec![Vec::new(); m_rem];
        for (li, &gi) in rem_nodes.iter().enumerate() {
            ladj[li] = adj[gi].iter().map(|&u| g2l[u as usize]).collect();
        }
        let mut triangles = vec![0u32; m_rem];
        let mut mark = vec![0u32; m_rem];
        for i in 0..m_rem {
            let tag = (i + 1) as u32;
            for &j in &ladj[i] {
                mark[j as usize] = tag;
            }
            let mut cnt = 0u32;
            for &j in &ladj[i] {
                for &k in &ladj[j as usize] {
                    if mark[k as usize] == tag {
                        cnt += 1;
                    }
                }
            }
            triangles[i] = cnt / 2;
        }
        let mut epoch = m_rem as u32;
        let score = |d: u32, t: u32| -> u64 {
            let fill = (d as u64) * (d.saturating_sub(1) as u64) / 2 - (t as u64);
            (fill << 20) | (d as u64)
        };

        // FIFO buckets (wavefront elimination -> lower fill and lower max_deg than LIFO / min-degree).
        const FILL_BUCKETS: usize = 16;
        const DEG_BUCKETS: usize = 16;
        let mut buckets: Vec<VecDeque<u32>> = vec![VecDeque::new(); FILL_BUCKETS * DEG_BUCKETS];
        let mut heap: BinaryHeap<Reverse<(u64, u32)>> = BinaryHeap::with_capacity(m_rem);
        let mut keys = vec![0u64; m_rem];
        let mut done = vec![false; m_rem];
        let mut min_b = buckets.len();

        let push_item = |i: u32,
                         sc: u64,
                         buckets: &mut [VecDeque<u32>],
                         heap: &mut BinaryHeap<Reverse<(u64, u32)>>,
                         min_b: &mut usize| {
            let f = (sc >> 20) as usize;
            let d = (sc & ((1 << 20) - 1)) as usize;
            if f < FILL_BUCKETS && d < DEG_BUCKETS {
                let bi = f * DEG_BUCKETS + d;
                buckets[bi].push_back(i);
                if bi < *min_b {
                    *min_b = bi;
                }
            } else {
                heap.push(Reverse((sc, i)));
            }
        };

        for i in 0..m_rem {
            let sc = score(ladj[i].len() as u32, triangles[i]);
            keys[i] = sc;
            push_item(i as u32, sc, &mut buckets, &mut heap, &mut min_b);
        }

        let mut dirty: Vec<u32> = Vec::with_capacity(256);
        let mut changed = vec![u32::MAX; m_rem];
        let mut in_clique = vec![u32::MAX; m_rem];

        for step in 0..m_rem {
            let step_u32 = step as u32;
            let v = loop {
                while min_b < buckets.len() && buckets[min_b].is_empty() {
                    min_b += 1;
                }
                let b_key = if min_b < buckets.len() {
                    (((min_b / DEG_BUCKETS) as u64) << 20) | ((min_b % DEG_BUCKETS) as u64)
                } else {
                    u64::MAX
                };
                let h_key = heap.peek().map(|Reverse((k, _))| *k).unwrap_or(u64::MAX);
                if b_key <= h_key && min_b < buckets.len() {
                    let cand = buckets[min_b].pop_front().unwrap() as usize;
                    if !done[cand] && keys[cand] == b_key {
                        break cand;
                    }
                } else {
                    let Reverse((k, cand)) = heap.pop().unwrap();
                    let cu = cand as usize;
                    if !done[cu] && keys[cu] == k {
                        break cu;
                    }
                }
            };
            done[v] = true;
            let fill_v = (keys[v] >> 20) as usize;
            rank0[rem_nodes[v]] = next_k;
            next_k += 1;
            let v_u32 = v as u32;
            let neighbors = std::mem::take(&mut ladj[v]);
            for &i in &neighbors {
                in_clique[i as usize] = step_u32;
            }
            for &i in &neighbors {
                let iu = i as usize;
                let row = &mut ladj[iu];
                let pos = row.iter().position(|&x| x == v_u32).unwrap();
                row.swap_remove(pos);
                let mut sub_t = 0u32;
                for &j in row.iter() {
                    if in_clique[j as usize] == step_u32 {
                        sub_t += 1;
                    }
                }
                triangles[iu] -= sub_t;
                dirty.push(i);
                changed[iu] = step_u32;
            }
            if fill_v > 0 && neighbors.len() > 1 {
                let deg_v = neighbors.len();
                for p in 0..deg_v {
                    let i = neighbors[p];
                    let iu = i as usize;
                    epoch = epoch.wrapping_add(1);
                    if epoch == 0 {
                        mark.fill(0);
                        epoch = 1;
                    }
                    for &j in &ladj[iu] {
                        mark[j as usize] = epoch;
                    }
                    for q in (p + 1)..deg_v {
                        let j = neighbors[q];
                        let ju = j as usize;
                        if mark[ju] == epoch {
                            continue;
                        }
                        for &u in &ladj[ju] {
                            let uu = u as usize;
                            if mark[uu] == epoch {
                                triangles[iu] += 1;
                                triangles[ju] += 1;
                                triangles[uu] += 1;
                                if changed[uu] != step_u32 {
                                    dirty.push(u);
                                    changed[uu] = step_u32;
                                }
                            }
                        }
                        ladj[iu].push(j);
                        ladj[ju].push(i);
                        mark[ju] = epoch;
                    }
                }
            }
            for &i in &dirty {
                let iu = i as usize;
                let key = score(ladj[iu].len() as u32, triangles[iu]);
                if key != keys[iu] {
                    keys[iu] = key;
                    push_item(i, key, &mut buckets, &mut heap, &mut min_b);
                }
            }
            dirty.clear();
        }
    }

    // Elimination-tree postorder sorted by subtree size for supernodal cache locality.
    let mut lower_head = vec![u32::MAX; n];
    let mut lower_next = vec![u32::MAX; orig_edges.len()];
    let mut lower_val = vec![0u32; orig_edges.len()];
    for (idx, &(a, b)) in orig_edges.iter().enumerate() {
        let ra = rank0[a as usize];
        let rb = rank0[b as usize];
        let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
        lower_val[idx] = lo as u32;
        lower_next[idx] = lower_head[hi];
        lower_head[hi] = idx as u32;
    }

    let mut anc = vec![u32::MAX; n];
    let mut parent = vec![u32::MAX; n];
    for v in 0..n {
        let mut e = lower_head[v];
        while e != u32::MAX {
            let mut u = lower_val[e as usize] as usize;
            while u < v {
                let next = anc[u];
                anc[u] = v as u32;
                if next == u32::MAX {
                    parent[u] = v as u32;
                    break;
                }
                u = next as usize;
            }
            e = lower_next[e as usize];
        }
    }

    let mut sub_size = vec![1u32; n];
    let mut child_cnt = vec![0u32; n];
    let mut roots = Vec::new();
    for k in 0..n {
        let p = parent[k];
        if p == u32::MAX {
            roots.push(k as u32);
        } else {
            sub_size[p as usize] += sub_size[k];
            child_cnt[p as usize] += 1;
        }
    }
    let mut child_ptr = vec![0usize; n + 1];
    for k in 0..n {
        child_ptr[k + 1] = child_ptr[k] + child_cnt[k] as usize;
    }
    let mut children = vec![0u32; child_ptr[n]];
    let mut fill_pos = child_ptr[..n].to_vec();
    for k in 0..n {
        let p = parent[k];
        if p != u32::MAX {
            children[fill_pos[p as usize]] = k as u32;
            fill_pos[p as usize] += 1;
        }
    }
    for k in 0..n {
        let s = child_ptr[k];
        let e = child_ptr[k + 1];
        if e - s > 1 {
            children[s..e].sort_unstable_by_key(|&c| sub_size[c as usize]);
        }
    }

    let mut post = vec![0usize; n];
    let mut p_idx = 0usize;
    let mut stack: Vec<(u32, usize)> = Vec::with_capacity(n);
    for &root in &roots {
        stack.push((root, child_ptr[root as usize]));
        while let Some((node, ci)) = stack.last_mut() {
            let nu = *node as usize;
            if *ci < child_ptr[nu + 1] {
                let ch = children[*ci];
                *ci += 1;
                stack.push((ch, child_ptr[ch as usize]));
            } else {
                post[nu] = p_idx;
                p_idx += 1;
                stack.pop();
            }
        }
    }

    let mut rank = vec![0usize; n];
    for orig in 0..n {
        rank[orig] = post[rank0[orig]];
    }
    rank
}

impl SymbolicPlan {
    /// Build an immutable `Arc<SymbolicPlan>` from `n` buses and ranked branch endpoints `ends`.
    pub fn build(n: usize, ends: &[[usize; 2]]) -> Arc<Self> {
        Arc::new(Self::new(n, ends))
    }

    /// Build an immutable `Arc<SymbolicPlan>` from `n` buses, ranked AC branch endpoints `ends`,
    /// and extra undirected edges (e.g., HVDC links) `extra_ends`.
    pub fn build_with_extra_edges(
        n: usize,
        ends: &[[usize; 2]],
        extra_ends: &[[usize; 2]],
    ) -> Arc<Self> {
        Arc::new(Self::new_with_extra_edges(n, ends, extra_ends))
    }

    /// Build a `SymbolicPlan` from `n` buses and ranked branch endpoints `ends`.
    pub fn new(n: usize, ends: &[[usize; 2]]) -> Self {
        Self::new_with_extra_edges(n, ends, &[])
    }

    /// Build a `SymbolicPlan` from `n` buses, ranked AC branch endpoints `ends`,
    /// and extra undirected edges `extra_ends` (appended after AC unique edges).
    pub fn new_with_extra_edges(
        n: usize,
        ends: &[[usize; 2]],
        extra_ends: &[[usize; 2]],
    ) -> Self {
        Self::new_with_extra_edges_mapped(n, ends, extra_ends).0
    }

    /// Build a `SymbolicPlan` and also return `(m_ac_uniq, extra_orig, extra_flip)`
    /// mapping each valid `extra_ends` edge to its unique edge index and flip flag.
    pub(crate) fn new_with_extra_edges_mapped(
        n: usize,
        ends: &[[usize; 2]],
        extra_ends: &[[usize; 2]],
    ) -> (Self, usize, Vec<u32>, Vec<u8>) {
        let m = ends.len();
        let mut raw_edges: Vec<(u32, u32, u32, u8)> = Vec::with_capacity(m);
        for (e, &[a, b]) in ends.iter().enumerate() {
            if a < b {
                raw_edges.push((a as u32, b as u32, e as u32, 0));
            } else {
                raw_edges.push((b as u32, a as u32, e as u32, 1));
            }
        }
        raw_edges.sort_unstable_by_key(|&(u, v, _, _)| (u, v));

        let mut orig_u = Vec::with_capacity(m + extra_ends.len());
        let mut orig_v = Vec::with_capacity(m + extra_ends.len());
        let mut branch_orig = vec![0u32; m];
        let mut branch_flip = vec![0u8; m];
        for &(u, v, e, fl) in &raw_edges {
            if orig_u.last() != Some(&u) || orig_v.last() != Some(&v) {
                orig_u.push(u);
                orig_v.push(v);
            }
            branch_orig[e as usize] = (orig_u.len() - 1) as u32;
            branch_flip[e as usize] = fl;
        }
        let m_ac_uniq = orig_u.len();
        let mut extra_orig = Vec::with_capacity(extra_ends.len());
        let mut extra_flip = Vec::with_capacity(extra_ends.len());
        for &[a, b] in extra_ends {
            if a >= n || b >= n || a == b {
                extra_orig.push(0);
                extra_flip.push(0);
                continue;
            }
            let (u, v, fl) = if a < b {
                (a as u32, b as u32, 0u8)
            } else {
                (b as u32, a as u32, 1u8)
            };
            let mut found_idx = None;
            // Binary search in sorted AC unique edges [0..m_ac_uniq)
            let mut lo = 0usize;
            let mut hi = m_ac_uniq;
            while lo < hi {
                let mid = (lo + hi) / 2;
                let key = (orig_u[mid], orig_v[mid]);
                if key == (u, v) {
                    found_idx = Some(mid as u32);
                    break;
                } else if key < (u, v) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if found_idx.is_none() {
                for idx in m_ac_uniq..orig_u.len() {
                    if orig_u[idx] == u && orig_v[idx] == v {
                        found_idx = Some(idx as u32);
                        break;
                    }
                }
            }
            let oi = match found_idx {
                Some(idx) => idx,
                None => {
                    let idx = orig_u.len() as u32;
                    orig_u.push(u);
                    orig_v.push(v);
                    idx
                }
            };
            extra_orig.push(oi);
            extra_flip.push(fl);
        }
        let m_uniq = orig_u.len();

        // Build per-bus CSR over unique undirected edges for parallel equilibration & residual checks.
        let mut bus_orig_cnt = vec![0u32; n];
        for idx in 0..m_uniq {
            bus_orig_cnt[orig_u[idx] as usize] += 1;
            bus_orig_cnt[orig_v[idx] as usize] += 1;
        }
        let mut bus_orig_ptr = vec![0u32; n + 1];
        for i in 0..n {
            bus_orig_ptr[i + 1] = bus_orig_ptr[i] + bus_orig_cnt[i];
        }
        let mut bus_orig_idx = vec![0u32; bus_orig_ptr[n] as usize];
        let mut bo_pos = bus_orig_ptr[..n].to_vec();
        for idx in 0..m_uniq {
            let u = orig_u[idx] as usize;
            let v = orig_v[idx] as usize;
            bus_orig_idx[bo_pos[u] as usize] = (idx as u32) << 1;
            bo_pos[u] += 1;
            bus_orig_idx[bo_pos[v] as usize] = ((idx as u32) << 1) | 1;
            bo_pos[v] += 1;
        }

        let mut lower_cnt = vec![0u32; n];
        for &v in &orig_v {
            lower_cnt[v as usize] += 1;
        }
        let mut lower_ptr = vec![0usize; n + 1];
        for v in 0..n {
            lower_ptr[v + 1] = lower_ptr[v] + lower_cnt[v] as usize;
        }
        let mut lower_u = vec![0u32; m_uniq];
        let mut lpos = lower_ptr[..n].to_vec();
        for idx in 0..m_uniq {
            let v = orig_v[idx] as usize;
            lower_u[lpos[v]] = orig_u[idx];
            lpos[v] += 1;
        }

        // Elimination tree.
        let mut anc = vec![u32::MAX; n];
        let mut parent = vec![u32::MAX; n];
        for v in 0..n {
            for &u0 in &lower_u[lower_ptr[v]..lower_ptr[v + 1]] {
                let mut u = u0 as usize;
                while u < v {
                    let next = anc[u];
                    anc[u] = v as u32;
                    if next == u32::MAX {
                        parent[u] = v as u32;
                        break;
                    }
                    u = next as usize;
                }
            }
        }

        // Exact symbolic column row sets via etree path traversal.
        let mut mark = vec![u32::MAX; n];
        let mut col_rows: Vec<Vec<u32>> = vec![Vec::new(); n];
        for v in 0..n {
            mark[v] = v as u32;
            for &u0 in &lower_u[lower_ptr[v]..lower_ptr[v + 1]] {
                let mut u = u0 as usize;
                while u < v && mark[u] != v as u32 {
                    mark[u] = v as u32;
                    col_rows[u].push(v as u32);
                    let p = parent[u];
                    if p == u32::MAX {
                        break;
                    }
                    u = p as usize;
                }
            }
        }

        // Exact fundamental supernodes + strict subset amalgamation (MAX_SN_W = 32).
        struct SnBuild {
            k0: usize,
            w: usize,
            rows: Vec<u32>,
        }
        let mut child_cnt = vec![0u32; n];
        for k in 0..n {
            if parent[k] != u32::MAX {
                child_cnt[parent[k] as usize] += 1;
            }
        }
        let mut sn_list: Vec<SnBuild> = Vec::with_capacity(n);
        let mut k = 0usize;
        while k < n {
            let k0 = k;
            let mut w = 1usize;
            while k + 1 < n
                && parent[k] == (k + 1) as u32
                && child_cnt[k + 1] == 1
                && col_rows[k].len() == col_rows[k + 1].len() + 1
            {
                k += 1;
                w += 1;
            }
            let rows = std::mem::take(&mut col_rows[k]);
            sn_list.push(SnBuild { k0, w, rows });
            k += 1;
        }

        const MAX_SN_W: usize = 32;
        let mut merged: Vec<SnBuild> = Vec::with_capacity(sn_list.len());
        for cur in sn_list {
            let mut cur = cur;
            while let Some(prev) = merged.last() {
                let prev_parent_in_cur = prev
                    .rows
                    .first()
                    .map(|&r| (r as usize) >= cur.k0 && (r as usize) < cur.k0 + cur.w)
                    .unwrap_or(false);
                let new_w = prev.w + cur.w;
                if !prev_parent_in_cur || new_w > MAX_SN_W || cur.rows.len() < 8 {
                    break;
                }
                let cur_end = (cur.k0 + cur.w) as u32;
                let mut pi = 0usize;
                while pi < prev.rows.len() && prev.rows[pi] < cur_end {
                    pi += 1;
                }
                let prev_in_cur = pi;
                let mut is_subset = true;
                let mut ci = 0usize;
                while pi < prev.rows.len() {
                    while ci < cur.rows.len() && cur.rows[ci] < prev.rows[pi] {
                        ci += 1;
                    }
                    if ci == cur.rows.len() || cur.rows[ci] != prev.rows[pi] {
                        is_subset = false;
                        break;
                    }
                    pi += 1;
                    ci += 1;
                }
                if !is_subset {
                    break;
                }
                let prev_after = prev.rows.len() - prev_in_cur;
                let added = prev.w * ((cur.w - prev_in_cur) + (cur.rows.len() - prev_after));
                if added <= 6 || added * 12 <= prev.w * (cur.w + cur.rows.len()) {
                    let prev = merged.pop().unwrap();
                    cur = SnBuild {
                        k0: prev.k0,
                        w: new_w,
                        rows: cur.rows,
                    };
                } else {
                    break;
                }
            }
            merged.push(cur);
        }

        let mut col_diag = vec![0u32; n];
        let mut col_row_ptr = vec![0u32; n + 1];
        let mut total_blocks = 0usize;
        let mut total_off_rows = 0usize;
        let mut max_deg = 0usize;
        let mut max_sn_w = 0usize;

        for sn in &merged {
            max_sn_w = max_sn_w.max(sn.w);
            for offset in 0..sn.w {
                let col = sn.k0 + offset;
                let rem_in_sn = sn.w - 1 - offset;
                let deg = rem_in_sn + sn.rows.len();
                max_deg = max_deg.max(deg);
                col_diag[col] = total_blocks as u32;
                total_blocks += 1 + deg;
                total_off_rows += deg;
                col_row_ptr[col + 1] = total_off_rows as u32;
            }
        }
        let mut row_idx = Vec::with_capacity(total_off_rows);
        for sn in &merged {
            for offset in 0..sn.w {
                let col = sn.k0 + offset;
                for r in (col + 1)..(sn.k0 + sn.w) {
                    row_idx.push(r as u32);
                }
                row_idx.extend_from_slice(&sn.rows);
            }
        }

        let find_blk = |i: usize, j: usize| -> u32 {
            let (lo, hi) = if i <= j { (i, j) } else { (j, i) };
            if lo == hi {
                col_diag[lo]
            } else {
                let s = col_row_ptr[lo] as usize;
                let e = col_row_ptr[lo + 1] as usize;
                let pos = row_idx[s..e].binary_search(&(hi as u32)).unwrap();
                col_diag[lo] + 1 + pos as u32
            }
        };

        let mut orig_edge_blk = Vec::with_capacity(m_uniq);
        for idx in 0..m_uniq {
            orig_edge_blk.push(find_blk(orig_u[idx] as usize, orig_v[idx] as usize));
        }

        let mut supernodes = Vec::with_capacity(merged.len());
        let mut sn_rows = Vec::new();
        let mut sn_upd = Vec::new();
        for sn in &merged {
            let row_start = sn_rows.len() as u32;
            sn_rows.extend_from_slice(&sn.rows);
            let r = sn.rows.len();
            let upd_start = sn_upd.len() as u32;
            for p in 0..r {
                let row_p = sn.rows[p];
                for q in 0..=p {
                    let col_q = sn.rows[q] as usize;
                    if q == p {
                        sn_upd.push(col_diag[col_q]);
                    } else {
                        let s = col_row_ptr[col_q] as usize;
                        let e = col_row_ptr[col_q + 1] as usize;
                        let pos = row_idx[s..e].binary_search(&row_p).unwrap();
                        sn_upd.push(col_diag[col_q] + 1 + pos as u32);
                    }
                }
            }
            supernodes.push(Supernode {
                k0: sn.k0 as u32,
                width: sn.w as u32,
                row_start,
                row_len: r as u32,
                upd_start,
            });
        }

        let plan = Self {
            n,
            m,
            m_uniq,
            total_blocks,
            max_deg,
            max_sn_w,
            col_diag,
            col_row_ptr,
            row_idx,
            supernodes,
            sn_rows,
            sn_upd,
            orig_u,
            orig_v,
            orig_edge_blk,
            branch_orig,
            branch_flip,
            bus_orig_ptr,
            bus_orig_idx,
        };
        (plan, m_ac_uniq, extra_orig, extra_flip)
    }

    /// Pure-Rust sparse scalar SPD LDL^T on the exact `SymbolicPlan` pattern.
    /// Solves `(L_w + 1e-6 * I) [x0, x1] = [rhs0, rhs1]` for weighted Laplacian `L_w`.
    pub fn solve_spd_2rhs(&self, weights: &[f64], rhs0: &mut [f64], rhs1: &mut [f64]) -> bool {
        let n = self.n;
        let m = self.branch_orig.len();
        if weights.len() != m || rhs0.len() != n || rhs1.len() != n {
            return false;
        }
        let mut vals = vec![0.0f64; self.total_blocks];
        for i in 0..n {
            vals[self.col_diag[i] as usize] = 1e-6;
        }
        for e in 0..m {
            let w = weights[e];
            if w == 0.0 {
                continue;
            }
            if !w.is_finite() || w < 0.0 {
                return false;
            }
            let oi = self.branch_orig[e] as usize;
            let u = self.orig_u[oi] as usize;
            let v = self.orig_v[oi] as usize;
            vals[self.col_diag[u] as usize] += w;
            vals[self.col_diag[v] as usize] += w;
            vals[self.orig_edge_blk[oi] as usize] -= w;
        }

        let mut d_inv = vec![0.0f64; n];
        let mut col_l = vec![0.0f64; self.max_deg + 1];
        let mut col_dl = vec![0.0f64; self.max_deg + 1];
        for k in 0..n {
            let d_idx = self.col_diag[k] as usize;
            let dk = vals[d_idx];
            if !(dk > 1e-18 && dk.is_finite()) {
                return false;
            }
            let inv = 1.0 / dk;
            d_inv[k] = inv;
            let rs = self.col_row_ptr[k] as usize;
            let re = self.col_row_ptr[k + 1] as usize;
            let deg = re - rs;
            let base = d_idx + 1;
            for p in 0..deg {
                let a = vals[base + p];
                let l = a * inv;
                vals[base + p] = l;
                col_l[p] = l;
                col_dl[p] = a;
            }
            let r0 = rhs0[k];
            let r1 = rhs1[k];
            for p in 0..deg {
                let row_p = self.row_idx[rs + p] as usize;
                let lp = col_l[p];
                rhs0[row_p] -= lp * r0;
                rhs1[row_p] -= lp * r1;
                let col_start = self.col_row_ptr[row_p] as usize;
                let col_end = self.col_row_ptr[row_p + 1] as usize;
                let dst_diag = self.col_diag[row_p] as usize;
                let dlp = col_dl[p];
                vals[dst_diag] -= lp * dlp;
                let mut pos = col_start;
                for q in (p + 1)..deg {
                    let row_q = self.row_idx[rs + q];
                    while pos < col_end && self.row_idx[pos] < row_q {
                        pos += 1;
                    }
                    vals[dst_diag + 1 + (pos - col_start)] -= col_l[q] * dlp;
                }
            }
        }
        for k in (0..n).rev() {
            let mut x0 = rhs0[k] * d_inv[k];
            let mut x1 = rhs1[k] * d_inv[k];
            let rs = self.col_row_ptr[k] as usize;
            let re = self.col_row_ptr[k + 1] as usize;
            let base = self.col_diag[k] as usize + 1;
            for p in 0..(re - rs) {
                let r = self.row_idx[rs + p] as usize;
                let l = vals[base + p];
                x0 -= l * rhs0[r];
                x1 -= l * rhs1[r];
            }
            rhs0[k] = x0;
            rhs1[k] = x1;
        }
        true
    }
}
