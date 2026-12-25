// robo_bool_engine: the boolean engine of robo boolean (SketchUp), in a process of its own.
// If anything goes wrong here (a bug, too little memory, a mesh that makes the library panic) only this
// process ends: SketchUp stays open and the plugin says that the operation did not work.
//
//   robo_bool_engine.exe <input.bin> <output.bin>
//   robo_bool_engine.exe --protocol <output.bin>   writes "RBP1", u32 PROTOCOL, u32 FEATURES: the plugin reads it before it
//                                                  sends anything (an engine older than protocol 3 answers "RBR1" with
//                                                  status 3 instead, as for a file it cannot read)
//
// Protocol 3 (plugin 1.1 and later), little-endian.
// Input:  "RBB3", u32 op (0 union, 1 subtract, 2 intersect, 3 split), u32 flags (P_PRECISE, P_OPEN_FIRST, P_OPEN_ALL),
//         f64 tolerance (the result is simplified at it), f64 weld (points closer than it become one), u32 meshes,
//         every mesh: u32 object, u32 points, points × 3 f64, u32 triangles, triangles × (3 u32 corners, u32 face)
//         (object 0 is the main object, 1, 2… the others; the face is the number SketchUp gave to the face the triangle
//          comes from). The meshes of object 0 are its parts (the groups nested inside it): subtract, intersect and split
//         work on every part by itself and keep them apart. The meshes of any other object are joined into one first.
//         Union joins everything.
// Output: "RBR2", u32 status (0 done, 1 empty, 2 open mesh, 3 failed), u32 detail (the open mesh), u32 holes filled,
//         u32 engine (ENGINE_EXACT, ENGINE_ROBUST, ENGINE_MIXED: the way the operation was really computed), u32 results,
//         every result: u32 part (the mesh of object 0 it comes from, NONE for a union or for the rest of the other
//                       object in a split), u32 role (0 the part cut or joined, 1 the common piece of a split, 2 the
//                       rest of the other object of a split),
//                       u32 points, points × 3 f64, u32 triangles, triangles × (3 u32 corners, u32 face, u32 turned)
//         (face: the input face the triangle lies on, or HOLE + (mesh << 20) + n for the n-th filled hole of that mesh
//          (0 = the first), or NONE; turned: 1 when the triangle looks the other way from that face, as the cut side of
//          a subtraction). A part with nothing left has no result.
//
// Protocol 2 (plugin 1.0) is still read, and answered in its own way: "RBB2", u32 op (+ PRECISE, OPEN_FIRST,
// OPEN_ALL), f64 tolerance, u32 meshes, every mesh without its object (mesh 0 the main object); answer "RBR1" as
// "RBR2" without the engine and without part and role. The weld is then WELD_V2.
//
// The computation is manifold-rust (a pure Rust port of Manifold, Apache-2.0). Two ways:
// - normal: BooleanEngine::Auto, the exact pipeline of Manifold (floating point with symbolic perturbation) between
//   clean solids, the robust engine for an object that could only be read as a triangle soup;
// - precise (P_PRECISE, "High precision" in the plugin): BooleanEngine::Robust for every step, exact rational
//   arithmetic on the arrangement of all the triangles: slower, but it also gets right objects whose triangles cross
//   each other or overlap (organic models, scans, solids put together), where the exact pipeline may lose parts.
// The way does not depend on the scale: "Optimize small models" is only a smaller tolerance and weld, sent by the plugin.
// Both ways give f64 coordinates in the end: the result is then simplified at the tolerance, because SketchUp merges
// points closer than about 0.001 inch and cannot make those faces (the result would come out with holes).
// Before the operation every mesh is welded, cleaned of flat and doubled triangles, closed where it has holes (a fan of
// triangles from the middle of every ring of open edges) and turned outwards if it was inside-out.

#![windows_subsystem = "windows"]

use manifold_rust::manifold::Manifold;
use manifold_rust::types::{BooleanEngine, Error, MeshGL64, OpType};
use std::collections::HashMap;
use std::io::{Read, Write};

const NONE: u32 = u32::MAX;
const HOLE: u32 = 0x8000_0000;
const PROTOCOL: u32 = 3;
const FEATURES: u32 = 1 | 2; // 1: the precise way, 2: parts of the main object kept apart
const MAX_MESHES: usize = 2047; // the mesh is kept in 11 bits of the number of a filled hole

// Protocol 3 flags.
const P_PRECISE: u32 = 1; // the precise way: the robust engine for every step
// the fills of the holes of the main object (P_OPEN_FIRST) or of every object (P_OPEN_ALL) are made a very low pyramid
// instead of flat: the plugin leaves those holes open ("Close into a solid" off), and a flat fill would be joined by
// the simplification to the flat face around it, so its triangles could no longer be told apart. They are never built.
const P_OPEN_FIRST: u32 = 2;
const P_OPEN_ALL: u32 = 4;

// Protocol 2: the same, added to the op.
const PRECISE: u32 = 0x100;
const OPEN_FIRST: u32 = 0x200;
const OPEN_ALL: u32 = 0x400;
// protocol 2: the points closer than this become one: well inside SketchUp's own tolerance (0.001 inch)
const WELD_V2: f64 = 1e-4;

const ENGINE_EXACT: u32 = 0;
const ENGINE_ROBUST: u32 = 1;
const ENGINE_MIXED: u32 = 2; // normal way: the exact pipeline, and the robust engine for objects read as triangle soup

#[derive(Clone, Default)]
struct Mesh {
    pos: Vec<[f64; 3]>,
    tris: Vec<[u32; 3]>,
    face: Vec<u32>,
}

// What the plugin asks.
struct Job {
    version: u32, // 2 or 3: the answer is written the same way
    op: u32,
    precise: bool,
    open_first: bool,
    open_all: bool,
    tolerance: f64,
    weld: f64,
    meshes: Vec<(u32, Mesh)>, // object, mesh
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("use: robo_bool_engine <input.bin> <output.bin> | --protocol <output.bin>");
        std::process::exit(2);
    }
    if args[1] == "--protocol" {
        if let Err(e) = write_file(&args[2], &protocol_bytes()) {
            eprintln!("cannot write {}: {e}", args[2]);
            std::process::exit(1);
        }
        return;
    }
    let output = args[2].clone();
    let input = args[1].clone();
    let (version, answer) =
        std::panic::catch_unwind(|| answer_for(&input)).unwrap_or_else(|_| (version_of(&input), Answer::status(3, 0)));
    if let Err(e) = write_answer(&output, &answer, version) {
        eprintln!("cannot write {output}: {e}");
        std::process::exit(1);
    }
}

fn protocol_bytes() -> Vec<u8> {
    let mut out = b"RBP1".to_vec();
    out.extend_from_slice(&PROTOCOL.to_le_bytes());
    out.extend_from_slice(&FEATURES.to_le_bytes());
    out
}

// The protocol of an input file (a failure is answered in the same protocol).
fn version_of(input: &str) -> u32 {
    let mut head = [0u8; 4];
    let ok = std::fs::File::open(input).and_then(|mut f| f.read_exact(&mut head)).is_ok();
    if ok && &head == b"RBB3" {
        3
    } else {
        2
    }
}

fn answer_for(input: &str) -> (u32, Answer) {
    match read_input(input) {
        Ok(job) => (job.version, run(job)),
        Err(e) => {
            eprintln!("cannot read {input}: {e}");
            (version_of(input), Answer::status(3, 0))
        }
    }
}

struct Piece {
    part: u32,
    role: u32,
    mesh: Mesh, // face = source face
    turned: Vec<u32>,
}

struct Answer {
    status: u32,
    detail: u32,
    holes: u32,
    engine: u32,
    results: Vec<Piece>,
}

impl Answer {
    fn status(status: u32, detail: u32) -> Self {
        Answer { status, detail, holes: 0, engine: ENGINE_EXACT, results: Vec::new() }
    }
}

// The engine of manifold-rust for every step: the precise way is always the robust one, whatever the size.
fn engine_for(precise: bool) -> BooleanEngine {
    if precise {
        BooleanEngine::Robust
    } else {
        BooleanEngine::Auto
    }
}

fn run(job: Job) -> Answer {
    let Job { op, precise, open_first, open_all, tolerance, weld, meshes, .. } = job;
    let lift = (tolerance * 50.0).max(1e-9);
    let mut tools: Vec<u32> = Vec::new(); // the other objects, in the order they come
    for (o, _) in &meshes {
        if *o != 0 && !tools.contains(o) {
            tools.push(*o);
        }
    }
    let mains = meshes.iter().filter(|(o, _)| *o == 0).count();
    let wrong = meshes.len() < 2
        || meshes.len() > MAX_MESHES
        || op > 3
        || !(tolerance >= 0.0 && tolerance.is_finite())
        || !(weld > 0.0 && weld.is_finite())
        || (op != 0 && (mains == 0 || tools.is_empty()))
        || (op == 3 && tools.len() != 1);
    if wrong {
        return Answer::status(3, 0);
    }

    let mut holes = 0u32;
    let mut table = Faces::default();
    let mut solids: Vec<(u32, Manifold)> = Vec::new();
    let mut soup = false; // an object could only be read as a triangle soup
    let mut prepared = Vec::new();
    let mut planes: Vec<(u32, [f64; 3], [f64; 3])> = Vec::new(); // the plane of every hole filled with a dome
    for (i, (object, mesh)) in meshes.into_iter().enumerate() {
        let mut m = weld_mesh(&mesh, weld);
        snap(&mut m, weld / 10.0);
        m = weld_mesh(&m, weld);
        clean(&mut m);
        let raise = if open_all || (open_first && object == 0) { lift } else { 0.0 };
        holes += close(&mut m, i as u32, raise, &mut planes);
        orient(&mut m);
        match solid(&m, &mut table) {
            Some((s, robust)) => {
                soup |= robust;
                solids.push((object, s));
            }
            None => return Answer::status(2, i as u32),
        }
        prepared.push(m);
    }

    let engine = engine_for(precise);
    // Many parts are joined two by two, level after level (a balanced tree): each step works on small solids, not on one
    // that grows with every part (a stair of 45 steps and four big pieces took minutes the long way, a second this way).
    let join = |list: Vec<&Manifold>| -> Manifold {
        let mut level: Vec<Manifold> = list.into_iter().cloned().collect();
        while level.len() > 1 {
            let mut next = Vec::with_capacity(level.len() / 2 + 1);
            let mut it = level.into_iter();
            while let Some(a) = it.next() {
                match it.next() {
                    Some(b) => next.push(a.boolean_with_engine(&b, OpType::Add, engine)),
                    None => next.push(a),
                }
            }
            level = next;
        }
        level.pop().unwrap()
    };
    // every other object as one solid (its parts joined), in order
    let others: Vec<Manifold> =
        tools.iter().map(|&t| join(solids.iter().filter(|(o, _)| *o == t).map(|(_, s)| s).collect())).collect();
    // the parts of the main object, with the mesh they come from
    let parts: Vec<(u32, &Manifold)> =
        solids.iter().enumerate().filter(|(_, (o, _))| *o == 0).map(|(i, (_, s))| (i as u32, s)).collect();
    let mut results: Vec<(u32, u32, Manifold)> = Vec::new(); // part, role, solid
    match op {
        0 => results.push((NONE, 0, join(solids.iter().map(|(_, s)| s).collect()))),
        1 | 2 => {
            let kind = if op == 1 { OpType::Subtract } else { OpType::Intersect };
            for (i, p) in &parts {
                let mut acc = (*p).clone();
                for other in &others {
                    acc = acc.boolean_with_engine(other, kind, engine);
                }
                results.push((*i, 0, acc));
            }
        }
        _ => {
            let tool = &others[0];
            for (i, p) in &parts {
                results.push((*i, 0, p.boolean_with_engine(tool, OpType::Subtract, engine)));
                results.push((*i, 1, p.boolean_with_engine(tool, OpType::Intersect, engine)));
            }
            // what of the other object lies outside the main one: it minus all the parts joined (tree), in one step. Taking
            // the parts off one after the other made the rest more complex at every step (28 steps took minutes)
            let all = join(parts.iter().map(|(_, p)| *p).collect());
            let rest = tool.boolean_with_engine(&all, OpType::Subtract, engine);
            results.push((NONE, 2, rest));
        }
    }
    if results.iter().any(|(_, _, r)| r.status() != Error::NoError && r.status() != Error::NotClosed && !r.is_empty()) {
        return Answer::status(3, 0);
    }

    let source = Source::new(&prepared);
    let mut answer = Answer::status(0, 0);
    answer.holes = holes;
    answer.engine = if precise {
        ENGINE_ROBUST
    } else if soup {
        ENGINE_MIXED
    } else {
        ENGINE_EXACT
    };
    for (part, role, r) in results {
        let r = tidy(r, tolerance);
        if r.is_empty() {
            continue;
        }
        let mut mesh = export(&r, Some(&table));
        if mesh.tris.is_empty() {
            continue;
        }
        let (faces, turned) = source.trace(&mesh);
        mesh.face = faces;
        flatten(&mut mesh, &planes);
        answer.results.push(Piece { part, role, mesh, turned });
    }
    if answer.results.is_empty() {
        answer.status = 1;
    }
    answer
}

// --- reading and writing ---------------------------------------------------------------------------------------------

fn read_input(path: &str) -> std::io::Result<Job> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?.read_to_end(&mut bytes)?;
    parse(&bytes)
}

fn parse(bytes: &[u8]) -> std::io::Result<Job> {
    let mut r = Reader { bytes, at: 0 };
    let version = match r.take(4)? {
        b"RBB3" => 3,
        b"RBB2" => 2,
        _ => return Err(std::io::Error::other("not a robo boolean file")),
    };
    let mut job =
        Job { version, op: 0, precise: false, open_first: false, open_all: false, tolerance: 0.0, weld: WELD_V2, meshes: Vec::new() };
    if version == 3 {
        job.op = r.u32()?;
        let flags = r.u32()?;
        if flags & !(P_PRECISE | P_OPEN_FIRST | P_OPEN_ALL) != 0 {
            return Err(std::io::Error::other("unknown flags"));
        }
        job.precise = flags & P_PRECISE != 0;
        job.open_first = flags & P_OPEN_FIRST != 0;
        job.open_all = flags & P_OPEN_ALL != 0;
        job.tolerance = r.f64()?;
        job.weld = r.f64()?;
    } else {
        let op = r.u32()?;
        job.precise = op & PRECISE != 0;
        job.open_first = op & OPEN_FIRST != 0;
        job.open_all = op & OPEN_ALL != 0;
        job.op = op & !(PRECISE | OPEN_FIRST | OPEN_ALL);
        job.tolerance = r.f64()?;
    }
    let count = r.u32()? as usize;
    for i in 0..count {
        // protocol 2: mesh 0 is the main object, every other mesh an object of its own
        let object = if version == 3 { r.u32()? } else { i as u32 };
        let points = r.u32()? as usize;
        let mut pos = Vec::with_capacity(points.min(r.left() / 24));
        for _ in 0..points {
            pos.push([r.f64()?, r.f64()?, r.f64()?]);
        }
        let triangles = r.u32()? as usize;
        let mut tris = Vec::with_capacity(triangles.min(r.left() / 16));
        let mut face = Vec::with_capacity(triangles.min(r.left() / 16));
        for _ in 0..triangles {
            let t = [r.u32()?, r.u32()?, r.u32()?];
            let f = r.u32()?;
            if t.iter().all(|&i| (i as usize) < points) {
                tris.push(t);
                face.push(f);
            }
        }
        job.meshes.push((object, Mesh { pos, tris, face }));
    }
    Ok(job)
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> std::io::Result<&[u8]> {
        if self.at + n > self.bytes.len() {
            return Err(std::io::Error::other("file too short"));
        }
        let s = &self.bytes[self.at..self.at + n];
        self.at += n;
        Ok(s)
    }
    fn left(&self) -> usize {
        self.bytes.len() - self.at
    }
    fn u32(&mut self) -> std::io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> std::io::Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

fn answer_bytes(a: &Answer, version: u32) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(if version == 3 { b"RBR2" } else { b"RBR1" });
    let mut head = vec![a.status, a.detail, a.holes];
    if version == 3 {
        head.push(a.engine);
    }
    head.push(a.results.len() as u32);
    for v in head {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for piece in &a.results {
        if version == 3 {
            out.extend_from_slice(&piece.part.to_le_bytes());
            out.extend_from_slice(&piece.role.to_le_bytes());
        }
        let mesh = &piece.mesh;
        out.extend_from_slice(&(mesh.pos.len() as u32).to_le_bytes());
        for p in &mesh.pos {
            for c in p {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        out.extend_from_slice(&(mesh.tris.len() as u32).to_le_bytes());
        for (i, t) in mesh.tris.iter().enumerate() {
            for v in [t[0], t[1], t[2], mesh.face[i], piece.turned[i]] {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    out
}

fn write_answer(path: &str, a: &Answer, version: u32) -> std::io::Result<()> {
    write_file(path, &answer_bytes(a, version))
}

fn write_file(path: &str, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = format!("{path}.part");
    std::fs::File::create(&tmp)?.write_all(bytes)?;
    std::fs::rename(&tmp, path)
}

// --- getting the objects ready ---------------------------------------------------------------------------------------

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn length(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

// The coordinates go to a grid finer than the weld (a tenth of it): two objects that share a plane (the sides of a box
// against the sides of another) get the same number on it, not two that differ by the noise of the last digits.
// Otherwise the exact engine sees two planes a hair apart and leaves a membrane of no thickness where they overlap.
fn snap(m: &mut Mesh, step: f64) {
    for p in &mut m.pos {
        for c in p.iter_mut() {
            *c = (*c / step).round() * step;
        }
    }
}

// Points closer than +step+ become one, so the triangles of next faces share their corners (the plugin sends a step well
// inside SketchUp's own tolerance, about 0.001 inch, and as much smaller with "Optimize small models").
// Every point looks for one already kept within +step+ in its own cell of the grid and in the 26 around it: two points a
// hair apart on the two sides of a cell border are one point too (a lookup by cell only missed them, left holes in the
// object and the holes were filled with small faces with no material).
fn weld_mesh(mesh: &Mesh, step: f64) -> Mesh {
    let mut cells: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
    let mut out = Mesh::default();
    let mut map = Vec::with_capacity(mesh.pos.len());
    let limit = step * step;
    for p in &mesh.pos {
        let key = [(p[0] / step).floor() as i64, (p[1] / step).floor() as i64, (p[2] / step).floor() as i64];
        let mut found = None;
        'look: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(list) = cells.get(&[key[0] + dx, key[1] + dy, key[2] + dz]) {
                        for &i in list {
                            let d = sub(*p, out.pos[i as usize]);
                            if dot(d, d) <= limit {
                                found = Some(i);
                                break 'look;
                            }
                        }
                    }
                }
            }
        }
        let id = found.unwrap_or_else(|| {
            out.pos.push(*p);
            let i = (out.pos.len() - 1) as u32;
            cells.entry(key).or_default().push(i);
            i
        });
        map.push(id);
    }
    for (i, t) in mesh.tris.iter().enumerate() {
        out.tris.push([map[t[0] as usize], map[t[1] as usize], map[t[2] as usize]]);
        out.face.push(mesh.face[i]);
    }
    out
}

// Flat triangles go, and so do triangles that are there twice: the same corners the same way (one is enough) or
// the other way round (a face doubled on both sides closes nothing: both go).
fn clean(m: &mut Mesh) {
    let mut seen: HashMap<[u32; 3], (usize, bool)> = HashMap::new();
    let mut keep = vec![true; m.tris.len()];
    for (i, t) in m.tris.iter().enumerate() {
        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            keep[i] = false;
            continue;
        }
        let n = cross(sub(m.pos[t[1] as usize], m.pos[t[0] as usize]), sub(m.pos[t[2] as usize], m.pos[t[0] as usize]));
        if length(n) < 1e-12 {
            keep[i] = false;
            continue;
        }
        let mut key = *t;
        key.sort_unstable();
        let parity = is_even(t, &key);
        match seen.get(&key) {
            Some(&(j, p)) => {
                keep[i] = false;
                if p != parity {
                    keep[j] = false;
                }
            }
            None => {
                seen.insert(key, (i, parity));
            }
        }
    }
    let mut i = 0;
    m.tris.retain(|_| {
        i += 1;
        keep[i - 1]
    });
    let mut j = 0;
    m.face.retain(|_| {
        j += 1;
        keep[j - 1]
    });
}

// Whether the corners of t are an even permutation of the sorted ones (same turning direction).
fn is_even(t: &[u32; 3], sorted: &[u32; 3]) -> bool {
    let rot = [[t[0], t[1], t[2]], [t[1], t[2], t[0]], [t[2], t[0], t[1]]];
    rot.iter().any(|r| r == sorted)
}

// Every ring of open edges (an edge used one way only) gets a fan of triangles from its middle, turned the other way
// from the triangles next to it, so the object is closed. Returns how many rings were filled.
fn close(m: &mut Mesh, object: u32, raise: f64, planes: &mut Vec<(u32, [f64; 3], [f64; 3])>) -> u32 {
    let mut count: HashMap<(u32, u32), i32> = HashMap::new();
    for t in &m.tris {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            *count.entry((a, b)).or_insert(0) += 1;
            *count.entry((b, a)).or_insert(0) -= 1;
        }
    }
    // the open edges, the way the fill must run: from b to a for an edge a→b with nothing coming back
    let mut out: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut open = 0;
    for (&(a, b), &c) in &count {
        for _ in 0..c.max(0) {
            out.entry(b).or_default().push(a);
            open += 1;
        }
    }
    if open == 0 {
        return 0;
    }
    let mut filled = 0;
    let starts: Vec<u32> = out.keys().copied().collect();
    for start in starts {
        while out.get(&start).is_some_and(|v| !v.is_empty()) {
            let mut ring = vec![start];
            let mut at = start;
            loop {
                let next = match out.get_mut(&at).and_then(|v| v.pop()) {
                    Some(n) => n,
                    None => break,
                };
                if next == start {
                    at = start;
                    break;
                }
                ring.push(next);
                at = next;
                if ring.len() > 1_000_000 {
                    break;
                }
            }
            if at != start || ring.len() < 3 {
                continue;
            }
            let n = ring.len() as f64;
            let mut c = [0.0; 3];
            for &v in &ring {
                for k in 0..3 {
                    c[k] += m.pos[v as usize][k] / n;
                }
            }
            let middle_flat = c;
            let mut plane_normal = None;
            if raise > 0.0 {
                // the middle goes out of the plane of the hole, on the side the fill looks to
                let mut normal = [0.0; 3];
                for i in 0..ring.len() {
                    let (a, b) = (m.pos[ring[i] as usize], m.pos[ring[(i + 1) % ring.len()] as usize]);
                    let t = cross(sub(a, c), sub(b, c));
                    for k in 0..3 {
                        normal[k] += t[k];
                    }
                }
                let l = length(normal);
                if l > 1e-30 {
                    for k in 0..3 {
                        c[k] -= normal[k] / l * raise;
                    }
                    plane_normal = Some([normal[0] / l, normal[1] / l, normal[2] / l]);
                }
            }
            m.pos.push(c);
            let middle = (m.pos.len() - 1) as u32;
            let id = HOLE + (object << 20) + filled; // which object the hole was in: the plugin may leave it open
            if let Some(n) = plane_normal {
                planes.push((id, middle_flat, n));
            }
            for i in 0..ring.len() {
                let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
                m.tris.push([middle, a, b]);
                m.face.push(id);
            }
            filled += 1;
        }
    }
    filled
}

// A hole that stays open is filled with a dome only to compute (see close). Where the dome met another object it left points
// that are not in the plane of the hole: the opening would then be bounded by a line that wanders off the edges around it. The
// points of the dome go back into the plane of the hole, along the dome's own direction, when that keeps every other
// triangle on them flat (the direction lies in its plane): the line is then straight.
fn flatten(m: &mut Mesh, planes: &[(u32, [f64; 3], [f64; 3])]) {
    if planes.is_empty() || m.face.len() != m.tris.len() {
        return;
    }
    let mut owner: HashMap<u32, usize> = HashMap::new(); // vertex -> plane
    for (t, &id) in m.tris.iter().zip(&m.face) {
        if let Some(k) = planes.iter().position(|p| p.0 == id) {
            for &v in t {
                owner.entry(v).or_insert(k);
            }
        }
    }
    if owner.is_empty() {
        return;
    }
    let mut blocked: HashMap<u32, bool> = HashMap::new();
    for (t, &id) in m.tris.iter().zip(&m.face) {
        if id >= HOLE {
            continue;
        }
        let (a, b, c) = (m.pos[t[0] as usize], m.pos[t[1] as usize], m.pos[t[2] as usize]);
        let mut n = cross(sub(b, a), sub(c, a));
        let l = length(n);
        if l < 1e-30 {
            continue;
        }
        for x in &mut n {
            *x /= l;
        }
        for &v in t {
            if let Some(&k) = owner.get(&v) {
                if dot(n, planes[k].2).abs() > 1e-9 {
                    blocked.insert(v, true);
                }
            }
        }
    }
    for (&v, &k) in &owner {
        if blocked.contains_key(&v) {
            continue;
        }
        let (_, c0, n) = planes[k];
        let p = m.pos[v as usize];
        let d = dot(sub(p, c0), n);
        if d != 0.0 {
            for i in 0..3 {
                m.pos[v as usize][i] = p[i] - n[i] * d;
            }
        }
    }
}

// An object whose faces all look inwards (its volume comes out negative) is turned outwards.
fn orient(m: &mut Mesh) {
    let mut volume = 0.0;
    for t in &m.tris {
        let (a, b, c) = (m.pos[t[0] as usize], m.pos[t[1] as usize], m.pos[t[2] as usize]);
        volume += dot(a, cross(b, c));
    }
    if volume < 0.0 {
        for t in &mut m.tris {
            t.swap(1, 2);
        }
    }
}

// The faces sent, numbered 0, 1, 2… for the engine (it keeps a face number in 31 bits: the numbers of the filled holes, from
// 2^31, would be lost) and back.
#[derive(Default)]
struct Faces {
    ids: Vec<u32>,
    index: HashMap<u32, u64>,
}

impl Faces {
    fn number(&mut self, id: u32) -> u64 {
        if let Some(&n) = self.index.get(&id) {
            return n;
        }
        let n = self.ids.len() as u64;
        self.ids.push(id);
        self.index.insert(id, n);
        n
    }
}

// The object as a solid of the engine, and whether it could only be read as a triangle soup (the robust import).
fn solid(m: &Mesh, table: &mut Faces) -> Option<(Manifold, bool)> {
    if m.tris.is_empty() {
        return None;
    }
    let mut gl = MeshGL64 { num_prop: 3, ..Default::default() };
    for p in &m.pos {
        gl.vert_properties.extend_from_slice(p);
    }
    for t in &m.tris {
        gl.tri_verts.extend(t.iter().map(|&i| i as u64));
    }
    // the face of every triangle goes in with it: the exact engine carries it through the operation, also where it joins
    // flat triangles again (the fill of an opening stays apart from the flat face around it)
    gl.face_id = m.face.iter().map(|&f| table.number(f)).collect();
    let exact = Manifold::from_mesh_gl64(&gl);
    if exact.status() == Error::NoError && !exact.is_empty() {
        return Some((exact, false));
    }
    let robust = Manifold::from_mesh_gl64_robust(&gl);
    if robust.status() == Error::NoError && !robust.is_empty() {
        return Some((robust, true));
    }
    None
}

// The result simplified at +tolerance+. A result of the robust engine is a triangle soup, which cannot be simplified as
// it is: it is imported again as a proper mesh first. If nothing works the result stays as it was.
fn tidy(r: Manifold, tolerance: f64) -> Manifold {
    if r.is_empty() || tolerance <= 0.0 {
        return r;
    }
    let good = |m: &Manifold| m.status() == Error::NoError && !m.is_empty();
    let s = r.simplify(tolerance);
    if good(&s) {
        return s;
    }
    let again = Manifold::from_mesh_gl64(&r.get_mesh_gl64(0));
    if good(&again) {
        let s = again.simplify(tolerance);
        if good(&s) {
            return s;
        }
    }
    r
}

fn export(r: &Manifold, table: Option<&Faces>) -> Mesh {
    let gl = r.get_mesh_gl64(0);
    let np = gl.num_prop as usize;
    let mut m = Mesh::default();
    if np < 3 {
        return m;
    }
    for v in 0..gl.num_vert() {
        let o = v * np;
        m.pos.push([gl.vert_properties[o], gl.vert_properties[o + 1], gl.vert_properties[o + 2]]);
    }
    for t in 0..gl.num_tri() {
        m.tris.push([gl.tri_verts[3 * t] as u32, gl.tri_verts[3 * t + 1] as u32, gl.tri_verts[3 * t + 2] as u32]);
    }
    // the faces the engine carried (empty or out of reach after the robust engine: then they are found by place)
    if let Some(table) = table {
        if gl.face_id.len() == m.tris.len() {
            m.face = gl.face_id.iter().map(|&f| table.ids.get(f as usize).copied().unwrap_or(NONE)).collect();
        }
    }
    m
}

// --- where each triangle of the result comes from --------------------------------------------------------------------

// All the triangles of the objects, in a grid of boxes: a point of the result finds the face it lies on by looking only
// at the triangles of its box.
struct Source {
    tris: Vec<([f64; 3], [f64; 3], [f64; 3], [f64; 3], u32)>, // corners, unit normal, face
    cells: HashMap<[i32; 3], Vec<u32>>,
    normals: HashMap<u32, [f64; 3]>, // the normal of every face sent
    min: [f64; 3],
    size: f64,
    tol: f64,
}

impl Source {
    fn new(meshes: &[Mesh]) -> Self {
        let mut tris = Vec::new();
        let mut min = [f64::MAX; 3];
        let mut max = [f64::MIN; 3];
        for m in meshes {
            for (i, t) in m.tris.iter().enumerate() {
                let (a, b, c) = (m.pos[t[0] as usize], m.pos[t[1] as usize], m.pos[t[2] as usize]);
                let n = cross(sub(b, a), sub(c, a));
                let l = length(n);
                if l < 1e-15 {
                    continue;
                }
                for p in [a, b, c] {
                    for k in 0..3 {
                        min[k] = min[k].min(p[k]);
                        max[k] = max[k].max(p[k]);
                    }
                }
                tris.push((a, b, c, [n[0] / l, n[1] / l, n[2] / l], m.face[i]));
            }
        }
        let extent = (0..3).map(|k| max[k] - min[k]).fold(0.0, f64::max).max(1e-6);
        let per_side = ((tris.len() as f64).cbrt() * 2.0).clamp(1.0, 160.0);
        let size = extent / per_side;
        let tol = (extent * 1e-7).max(2e-4);
        let mut cells: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
        for (i, (a, b, c, _, _)) in tris.iter().enumerate() {
            let mut lo = [0i32; 3];
            let mut hi = [0i32; 3];
            for k in 0..3 {
                let l = a[k].min(b[k]).min(c[k]) - tol;
                let h = a[k].max(b[k]).max(c[k]) + tol;
                lo[k] = ((l - min[k]) / size).floor() as i32;
                hi[k] = ((h - min[k]) / size).floor() as i32;
            }
            for x in lo[0]..=hi[0] {
                for y in lo[1]..=hi[1] {
                    for z in lo[2]..=hi[2] {
                        cells.entry([x, y, z]).or_default().push(i as u32);
                    }
                }
            }
        }
        let normals = tris.iter().map(|(_, _, _, normal, face)| (*face, *normal)).collect();
        Source { tris, cells, normals, min, size, tol }
    }

    fn cell(&self, p: [f64; 3]) -> [i32; 3] {
        [
            ((p[0] - self.min[0]) / self.size).floor() as i32,
            ((p[1] - self.min[1]) / self.size).floor() as i32,
            ((p[2] - self.min[2]) / self.size).floor() as i32,
        ]
    }

    // For every triangle of the result: the face it lies on and whether it looks the other way. The face the engine carried
    // through is used when it is one of the faces sent (and lies on the same plane); otherwise the face is found by place.
    fn trace(&self, m: &Mesh) -> (Vec<u32>, Vec<u32>) {
        let mut faces = Vec::with_capacity(m.tris.len());
        let mut turned = Vec::with_capacity(m.tris.len());
        for (k, t) in m.tris.iter().enumerate() {
            let (a, b, c) = (m.pos[t[0] as usize], m.pos[t[1] as usize], m.pos[t[2] as usize]);
            let center = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
            let n = cross(sub(b, a), sub(c, a));
            let carried = m.face.get(k).and_then(|f| self.normals.get(f).map(|normal| (*f, *normal)));
            let carried = carried.filter(|(_, normal)| (dot(n, *normal) / length(n).max(1e-30)).abs() > 0.999);
            match carried.or_else(|| self.find(center, n)) {
                Some((face, normal)) => {
                    faces.push(face);
                    turned.push(u32::from(dot(n, normal) < 0.0));
                }
                None => {
                    faces.push(NONE);
                    turned.push(0);
                }
            }
        }
        (faces, turned)
    }

    fn find(&self, p: [f64; 3], n: [f64; 3]) -> Option<(u32, [f64; 3])> {
        let nl = length(n).max(1e-30);
        let mut best: Option<(f64, u32, [f64; 3])> = None;
        let home = self.cell(p);
        for reach in 0..2 {
            for dx in -reach..=reach {
                for dy in -reach..=reach {
                    for dz in -reach..=reach {
                        let key = [home[0] + dx, home[1] + dy, home[2] + dz];
                        let Some(list) = self.cells.get(&key) else { continue };
                        for &i in list {
                            let (a, b, c, normal, face) = self.tris[i as usize];
                            // the same plane (either way round) and the point inside the triangle
                            if (dot(n, normal) / nl).abs() < 0.999 {
                                continue;
                            }
                            let d = dot(sub(p, a), normal).abs();
                            if d > self.tol * 10.0 {
                                continue;
                            }
                            let out = outside(p, a, b, c, normal);
                            let score = d + out;
                            if best.is_none_or(|(s, _, _)| score < s) {
                                best = Some((score, face, normal));
                            }
                        }
                    }
                }
            }
            if let Some((s, f, nn)) = best {
                if s <= self.tol * 10.0 {
                    return Some((f, nn));
                }
            }
        }
        best.map(|(_, f, nn)| (f, nn))
    }
}

// How far p is outside the triangle abc (0 when inside), measured in its plane.
fn outside(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3], n: [f64; 3]) -> f64 {
    let mut worst: f64 = 0.0;
    for (u, v) in [(a, b), (b, c), (c, a)] {
        let edge = sub(v, u);
        let inward = cross(n, edge);
        let l = length(inward);
        if l < 1e-30 {
            continue;
        }
        let side = dot(sub(p, u), inward) / l;
        worst = worst.max(-side);
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(o: [f64; 3], s: f64, first_face: u32) -> Mesh {
        let mut pos = Vec::new();
        for i in 0..8 {
            pos.push([
                o[0] + s * f64::from(i & 1),
                o[1] + s * f64::from((i >> 1) & 1),
                o[2] + s * f64::from((i >> 2) & 1),
            ]);
        }
        // the six sides, outwards, two triangles each
        let quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let mut tris = Vec::new();
        let mut face = Vec::new();
        for (f, q) in quads.iter().enumerate() {
            tris.push([q[0], q[1], q[2]]);
            tris.push([q[0], q[2], q[3]]);
            face.push(first_face + f as u32);
            face.push(first_face + f as u32);
        }
        Mesh { pos, tris, face }
    }

    fn volume(m: &Mesh) -> f64 {
        m.tris.iter().map(|t| dot(m.pos[t[0] as usize], cross(m.pos[t[1] as usize], m.pos[t[2] as usize]))).sum::<f64>() / 6.0
    }

    fn go(op: u32, meshes: Vec<Mesh>) -> Answer {
        go_at(op, 0.001, meshes)
    }

    fn go_at(op: u32, tolerance: f64, meshes: Vec<Mesh>) -> Answer {
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("rbb_test_{}_{}_{}", op, n, std::process::id()));
        let path = dir.to_string_lossy().to_string();
        let mut out = Vec::new();
        out.extend_from_slice(b"RBB2");
        out.extend_from_slice(&op.to_le_bytes());
        out.extend_from_slice(&tolerance.to_le_bytes());
        out.extend_from_slice(&(meshes.len() as u32).to_le_bytes());
        for m in &meshes {
            out.extend_from_slice(&(m.pos.len() as u32).to_le_bytes());
            for p in &m.pos {
                for c in p {
                    out.extend_from_slice(&c.to_le_bytes());
                }
            }
            out.extend_from_slice(&(m.tris.len() as u32).to_le_bytes());
            for (i, t) in m.tris.iter().enumerate() {
                for v in [t[0], t[1], t[2], m.face[i]] {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        std::fs::write(&path, out).unwrap();
        let a = run(read_input(&path).unwrap());
        let _ = std::fs::remove_file(&path);
        a
    }

    #[test]
    fn union_subtract_intersect_split() {
        let a = || cube([0.0; 3], 2.0, 0);
        let b = || cube([1.0, 1.0, 1.0], 2.0, 100);
        let u = go(0, vec![a(), b()]);
        assert_eq!(u.status, 0);
        assert!((volume(&u.results[0].mesh) - 15.0).abs() < 1e-9);
        let s = go(1, vec![a(), b()]);
        assert!((volume(&s.results[0].mesh) - 7.0).abs() < 1e-9);
        // the cut walls come from the cube that cuts, turned round
        let (m, turned) = (&s.results[0].mesh, &s.results[0].turned);
        assert!(m.face.iter().zip(turned).any(|(&f, &t)| f >= 100 && f < 106 && t == 1));
        assert!(m.face.iter().all(|&f| f != NONE));
        let i = go(2, vec![a(), b()]);
        assert!((volume(&i.results[0].mesh) - 1.0).abs() < 1e-9);
        let sp = go(3, vec![a(), b()]);
        assert_eq!(sp.results.len(), 3);
        let far = go(2, vec![a(), cube([5.0; 3], 1.0, 100)]);
        assert_eq!(far.status, 1);
    }

    #[test]
    fn open_and_inside_out_objects() {
        // a cube with its top missing is closed by a fan; an inside-out cube is turned
        let mut open = cube([0.0; 3], 2.0, 0);
        open.tris.truncate(10);
        open.face.truncate(10);
        let mut inside_out = cube([1.0, 1.0, 1.0], 2.0, 100);
        for t in &mut inside_out.tris {
            t.swap(1, 2);
        }
        let u = go(0, vec![open, inside_out]);
        assert_eq!(u.status, 0);
        assert_eq!(u.holes, 1);
        assert!((volume(&u.results[0].mesh) - 15.0).abs() < 1e-9);
    }

    // What SketchUp would do with the answer: points closer than 0.001 inch become one. Returns the triangles that would
    // vanish and the edges left open.
    fn sketchup_view(m: &Mesh) -> (usize, usize) {
        let mut welded = weld_at(m, 0.001);
        let before = welded.tris.len();
        welded.tris.retain(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]);
        let lost = before - welded.tris.len();
        let mut count: HashMap<(u32, u32), i32> = HashMap::new();
        for t in &welded.tris {
            for k in 0..3 {
                *count.entry((t[k], t[(k + 1) % 3])).or_insert(0) += 1;
                *count.entry((t[(k + 1) % 3], t[k])).or_insert(0) -= 1;
            }
        }
        (lost, count.values().filter(|&&c| c > 0).count())
    }

    fn weld_at(m: &Mesh, step: f64) -> Mesh {
        let mut index: HashMap<[i64; 3], u32> = HashMap::new();
        let mut out = Mesh::default();
        let map: Vec<u32> = m
            .pos
            .iter()
            .map(|p| {
                let key = [(p[0] / step).round() as i64, (p[1] / step).round() as i64, (p[2] / step).round() as i64];
                *index.entry(key).or_insert_with(|| {
                    out.pos.push(*p);
                    (out.pos.len() - 1) as u32
                })
            })
            .collect();
        out.tris = m.tris.iter().map(|t| [map[t[0] as usize], map[t[1] as usize], map[t[2] as usize]]).collect();
        out
    }

    #[test]
    fn answer_fits_sketchup() {
        // spheres of different sizes, from 10 inches to a tenth of an inch, cut by each other
        for radius in [10.0, 1.0, 0.1] {
            let sphere = |x: f64, first: u32| {
                let s = Manifold::sphere(radius, 96);
                let mut m = export(&s, None);
                for p in &mut m.pos {
                    p[0] += x;
                }
                m.face = (0..m.tris.len() as u32).map(|i| first + i).collect();
                m
            };
            for op in 0..4 {
                let r = go(op, vec![sphere(0.0, 0), sphere(radius * 0.73, 100_000)]);
                for m in r.results.iter().map(|p| &p.mesh) {
                    let (lost, open) = sketchup_view(m);
                    println!("radius {radius} op {op}: {} triangles, {lost} lost, {open} open edges", m.tris.len());
                    assert_eq!(open, 0, "radius {radius} op {op}");
                    if radius >= 1.0 {
                        assert_eq!(lost, 0, "radius {radius} op {op}");
                    }
                }
            }
        }
    }

    // A cube 4 x 4 x 4 whose top face has a square opening of 2 x 2 in the middle (the top is a ring of 8 triangles).
    fn cube_with_opening() -> Mesh {
        let mut m = cube([0.0; 3], 4.0, 0);
        // the top of cube() is the side [4, 5, 7, 6] (z = 4): triangles 2 and 3
        m.tris.remove(3);
        m.face.remove(3);
        m.tris.remove(2);
        m.face.remove(2);
        let outer = [4u32, 5, 7, 6]; // (0,0) (4,0) (4,4) (0,4) at z = 4
        let base = m.pos.len() as u32;
        m.pos.extend_from_slice(&[[1.0, 1.0, 4.0], [3.0, 1.0, 4.0], [3.0, 3.0, 4.0], [1.0, 3.0, 4.0]]);
        let inner = [base, base + 1, base + 2, base + 3];
        for k in 0..4 {
            let (o1, o2, i1, i2) = (outer[k], outer[(k + 1) % 4], inner[k], inner[(k + 1) % 4]);
            m.tris.push([o1, o2, i2]);
            m.tris.push([o1, i2, i1]);
            m.face.push(1);
            m.face.push(1);
        }
        m
    }

    fn area_of(m: &Mesh, keep: impl Fn(u32) -> bool) -> f64 {
        m.tris
            .iter()
            .zip(&m.face)
            .filter(|(_, &f)| keep(f))
            .map(|(t, _)| length(cross(sub(m.pos[t[1] as usize], m.pos[t[0] as usize]), sub(m.pos[t[2] as usize], m.pos[t[0] as usize]))) / 2.0)
            .sum()
    }

    #[test]
    fn an_opening_in_a_flat_face_is_still_known() {
        // the fill of the opening lies on the same plane as the face around it: the answer must still tell its triangles
        // (2 x 2 = 4 square inches), so the plugin can leave the opening open
        for precise in [0, PRECISE] {
            let r = go_at(1 | precise | OPEN_FIRST, 0.0015, vec![cube_with_opening(), cube([3.0, -1.0, -1.0], 2.0, 100)]);
            assert_eq!(r.status, 0);
            assert_eq!(r.holes, 1);
            let m = &r.results[0].mesh;
            let hole = area_of(m, |f| f != NONE && f >= HOLE && ((f - HOLE) >> 20) == 0);
            let wood = area_of(m, |f| f == 1);
            println!("precise {precise}: area of the opening {hole:.4}, of the top around it {wood:.4}");
            assert!((wood - 12.0).abs() < 1e-6, "top around the opening {wood}");
            assert!(hole >= 4.0 - 1e-6 && hole < 4.1, "area of the opening {hole}");
        }
    }

    #[test]
    fn precise_way_with_points_a_little_apart() {
        // every face sends its own corners, a billionth of an inch apart from those of the next face (rounding of the
        // transformations in SketchUp): they must still be welded, with no hole to fill
        let c = cube([0.0; 3], 2.0, 0);
        let mut loose = Mesh::default();
        for (i, t) in c.tris.iter().enumerate() {
            let base = loose.pos.len() as u32;
            for &v in t {
                let p = c.pos[v as usize];
                let d = 1e-9 * (i as f64 + 1.0);
                loose.pos.push([p[0] + d, p[1] - d, p[2] + d]);
            }
            loose.tris.push([base, base + 1, base + 2]);
            loose.face.push(c.face[i]);
        }
        let r = go_at(1 | PRECISE, 0.0015 / 1000.0, vec![loose, cube([1.0, 1.0, 1.0], 2.0, 100)]);
        assert_eq!(r.status, 0);
        assert_eq!(r.holes, 0, "points a little apart were not welded: holes filled");
        assert!((volume(&r.results[0].mesh) - 7.0).abs() < 1e-6);
    }

    #[test]
    fn points_across_a_cell_border_are_welded() {
        // corners sitting exactly on the border between two cells of the welding grid, one face a hair on one side, the
        // next face a hair on the other: still one point
        let step = 1e-4;
        let mut c = cube([0.0; 3], 2.0, 0);
        for p in &mut c.pos {
            for k in p.iter_mut() {
                *k = (*k / step).round() * step + step * 0.5;
            }
        }
        let mut loose = Mesh::default();
        for (i, t) in c.tris.iter().enumerate() {
            let base = loose.pos.len() as u32;
            for &v in t {
                let p = c.pos[v as usize];
                let d = if i % 2 == 0 { 1e-12 } else { -1e-12 };
                loose.pos.push([p[0] + d, p[1] + d, p[2] + d]);
            }
            loose.tris.push([base, base + 1, base + 2]);
            loose.face.push(c.face[i]);
        }
        let r = go(1, vec![loose, cube([1.0, 1.0, 1.0], 2.0, 100)]);
        assert_eq!(r.status, 0);
        assert_eq!(r.holes, 0, "points across a cell border were not welded");
    }

    #[test]
    fn precise_way_for_small_objects() {
        // "Optimize small models": built 1000 times bigger in SketchUp, so the tolerance is 1000 times smaller
        for radius in [0.1, 0.01] {
            let sphere = |x: f64, first: u32| {
                let s = Manifold::sphere(radius, 96);
                let mut m = export(&s, None);
                for p in &mut m.pos {
                    p[0] += x;
                }
                m.face = (0..m.tris.len() as u32).map(|i| first + i).collect();
                m
            };
            for op in 0..4 {
                let t = std::time::Instant::now();
                let r = go_at(op | PRECISE, 0.0015 / 1000.0, vec![sphere(0.0, 0), sphere(radius * 0.73, 100_000)]);
                assert_eq!(r.status, 0);
                for m in r.results.iter().map(|p| &p.mesh) {
                    let mut big = m.clone();
                    for p in &mut big.pos {
                        for c in p.iter_mut() {
                            *c *= 1000.0;
                        }
                    }
                    let (lost, open) = sketchup_view(&big);
                    println!("precise radius {radius} op {op}: {} triangles, {lost} lost, {open} open, {:?}", m.tris.len(), t.elapsed());
                    assert_eq!((lost, open), (0, 0), "radius {radius} op {op}");
                }
            }
        }
    }

    // cargo test --release -- --ignored --nocapture
    #[test]
    #[ignore]
    fn heavy() {
        let sphere = |x: f64, first: u32| {
            let s = Manifold::sphere(1.0, 256);
            let mut m = export(&s, None);
            for p in &mut m.pos {
                p[0] += x;
            }
            m.face = (0..m.tris.len() as u32).map(|i| first + i).collect();
            m
        };
        let a = sphere(0.0, 0);
        let b = sphere(0.7, 1_000_000);
        println!("triangles: {} + {}", a.tris.len(), b.tris.len());
        for op in 0..4 {
            let t = std::time::Instant::now();
            let r = go(op, vec![a.clone(), b.clone()]);
            let tris: usize = r.results.iter().map(|p| p.mesh.tris.len()).sum();
            let lost = r.results.iter().flat_map(|p| p.mesh.face.iter()).filter(|&&f| f == NONE).count();
            println!("op {op}: status {} results {} triangles {tris} without face {lost} in {:?}", r.status, r.results.len(), t.elapsed());
        }
    }

    #[test]
    fn welded_faces_and_doubled_faces() {
        // every face sends its own corners (as SketchUp does): welded back into one closed object
        let c = cube([0.0; 3], 2.0, 0);
        let mut loose = Mesh::default();
        for (i, t) in c.tris.iter().enumerate() {
            let base = loose.pos.len() as u32;
            for &v in t {
                loose.pos.push(c.pos[v as usize]);
            }
            loose.tris.push([base, base + 1, base + 2]);
            loose.face.push(c.face[i]);
        }
        // a face inside it, on both sides: closes nothing, must go
        let base = loose.pos.len() as u32;
        loose.pos.extend_from_slice(&[[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [2.0, 2.0, 1.0]]);
        loose.tris.push([base, base + 1, base + 2]);
        loose.tris.push([base, base + 2, base + 1]);
        loose.face.extend_from_slice(&[50, 50]);
        let s = go(1, vec![loose, cube([1.0, 1.0, 1.0], 2.0, 100)]);
        assert_eq!(s.status, 0);
        assert_eq!(s.holes, 0);
        assert!((volume(&s.results[0].mesh) - 7.0).abs() < 1e-9);
    }

    // --- protocol 3 ------------------------------------------------------------------------------------------------

    // A box from o, size s, its faces numbered from first_face.
    fn cuboid(o: [f64; 3], s: [f64; 3], first_face: u32) -> Mesh {
        let mut m = cube([0.0; 3], 1.0, first_face);
        for p in &mut m.pos {
            for k in 0..3 {
                p[k] = o[k] + p[k] * s[k];
            }
        }
        m
    }

    fn pack3(op: u32, flags: u32, tolerance: f64, weld: f64, meshes: &[(u32, Mesh)]) -> Vec<u8> {
        let mut out = b"RBB3".to_vec();
        out.extend_from_slice(&op.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&tolerance.to_le_bytes());
        out.extend_from_slice(&weld.to_le_bytes());
        out.extend_from_slice(&(meshes.len() as u32).to_le_bytes());
        for (object, m) in meshes {
            out.extend_from_slice(&object.to_le_bytes());
            out.extend_from_slice(&(m.pos.len() as u32).to_le_bytes());
            for p in &m.pos {
                for c in p {
                    out.extend_from_slice(&c.to_le_bytes());
                }
            }
            out.extend_from_slice(&(m.tris.len() as u32).to_le_bytes());
            for (i, t) in m.tris.iter().enumerate() {
                for v in [t[0], t[1], t[2], m.face[i]] {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        out
    }

    fn go3(op: u32, flags: u32, meshes: Vec<(u32, Mesh)>) -> Answer {
        go3_at(op, flags, 0.0015, 1e-4, meshes)
    }

    fn go3_at(op: u32, flags: u32, tolerance: f64, weld: f64, meshes: Vec<(u32, Mesh)>) -> Answer {
        run(parse(&pack3(op, flags, tolerance, weld, &meshes)).unwrap())
    }

    // The volume of every result, as (part, role, volume), and whether SketchUp would build each one closed.
    fn pieces(a: &Answer) -> Vec<(u32, u32, f64)> {
        a.results.iter().map(|p| (p.part, p.role, volume(&p.mesh))).collect()
    }

    fn all_closed(a: &Answer) -> bool {
        a.results.iter().all(|p| sketchup_view(&p.mesh) == (0, 0))
    }

    fn near(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn protocol_query_tells_version_and_precise_way() {
        let b = protocol_bytes();
        assert_eq!(&b[0..4], b"RBP1");
        assert_eq!(u32::from_le_bytes(b[4..8].try_into().unwrap()), 3);
        assert_ne!(u32::from_le_bytes(b[8..12].try_into().unwrap()) & 1, 0, "precise way among the features");
    }

    #[test]
    fn subtract_with_four_coplanar_sides() {
        // a cube and a box that share the planes of four sides (a bug seen in SketchUp)
        let a = cuboid([0.0; 3], [19.685; 3], 0);
        // the same planes, but the last digits differ, as the numbers of SketchUp do
        let b = cuboid([8.2046, -1.8e-15, 0.0], [19.685, 19.685 + 3.0e-15, 19.685], 100);
        for flags in [0, P_PRECISE] {
            let r = go3(1, flags, vec![(0, a.clone()), (1, b.clone())]);
            assert_eq!(r.status, 0, "flags {flags}");
            let v: Vec<f64> = pieces(&r).iter().map(|x| x.2).collect();
            assert_eq!(v.len(), 1, "flags {flags}");
            assert!(near(v[0], 8.2046 * 19.685 * 19.685), "flags {flags}: volume {}", v[0]);
            assert!(all_closed(&r), "flags {flags}");
            let hi = r.results.iter().flat_map(|res| res.mesh.pos.iter()).fold(0.0f64, |m, p| m.max(p[0]));
            assert!(hi < 8.21, "flags {flags}: a point at x = {hi}");
        }
    }

    #[test]
    fn real_input_cube_with_a_hole_minus_a_box_with_the_same_planes() {
        // The input SketchUp sent (robo boolean, subtract): a cube with a round opening in one side, and a box that
        // shares four planes with it, the box starting in the middle of the opening. Before: a half disc of the box face
        // stayed on the opening, a flap of no thickness on the back and, in the precise way, oblique faces.
        let bytes = include_bytes!("../tests/cube_with_hole_minus_box.bin");
        let path = std::env::temp_dir().join("robo_bool_engine_test_real_input.bin");
        std::fs::write(&path, bytes).unwrap();
        for precise in [false, true] {
            let mut job = read_input(path.to_str().unwrap()).unwrap();
            job.precise = precise;
            let r = run(job);
            assert_eq!(r.status, 0, "precise {precise}");
            let hi = r.results.iter().flat_map(|res| res.mesh.pos.iter()).fold(0.0f64, |m, p| m.max(p[0]));
            assert!(hi < 8.21, "precise {precise}: a point at x = {hi}, the cut is at 8.2046");
            // the opening (left open) is bounded on the cut plane by a straight line, in the plane of the side it is in (y = 0)
            for res in &r.results {
                for (t, &id) in res.mesh.tris.iter().zip(&res.mesh.face) {
                    if id >= HOLE {
                        continue;
                    }
                    for &v in t {
                        let p = res.mesh.pos[v as usize];
                        if (p[0] - 8.2046).abs() < 1e-3 && p[2] > 9.0 && p[2] < 14.0 {
                            assert!(p[1].abs() < 1e-6, "precise {precise}: a point of the cut at y = {}", p[1]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_precise_flag_chooses_the_robust_engine_for_every_operation() {
        assert_eq!(engine_for(true), BooleanEngine::Robust);
        assert_eq!(engine_for(false), BooleanEngine::Auto);
        let a = || cube([0.0; 3], 2.0, 0);
        let b = || cube([1.0, 1.0, 1.0], 2.0, 100);
        // expected volumes: union 15, subtract 7, intersect 1, split 7 + 1 + 7
        let expected: [&[f64]; 4] = [&[15.0], &[7.0], &[1.0], &[7.0, 1.0, 7.0]];
        for op in 0..4u32 {
            for (flags, engine) in [(0, ENGINE_EXACT), (P_PRECISE, ENGINE_ROBUST)] {
                let r = go3(op, flags, vec![(0, a()), (1, b())]);
                assert_eq!(r.status, 0, "op {op} flags {flags}");
                assert_eq!(r.engine, engine, "op {op} flags {flags}: the way told in the answer");
                let v: Vec<f64> = pieces(&r).iter().map(|x| x.2).collect();
                assert_eq!(v.len(), expected[op as usize].len(), "op {op}");
                for (got, want) in v.iter().zip(expected[op as usize]) {
                    assert!(near(*got, *want), "op {op} flags {flags}: volume {got} instead of {want}");
                }
                assert!(all_closed(&r), "op {op} flags {flags}");
            }
        }
    }

    #[test]
    fn the_precise_way_does_not_depend_on_the_scale() {
        // the same objects 1000 times smaller with a tolerance and a weld 1000 times smaller ("Optimize small models"
        // only): the precise way is still the robust engine, and the volumes scale as they should
        let a = cube([0.0; 3], 0.002, 0);
        let b = cube([0.001, 0.001, 0.001], 0.002, 100);
        for (flags, engine) in [(0, ENGINE_EXACT), (P_PRECISE, ENGINE_ROBUST)] {
            let r = go3_at(1, flags, 0.0015 / 1000.0, 1e-7, vec![(0, a.clone()), (1, b.clone())]);
            assert_eq!((r.status, r.engine), (0, engine));
            assert!((volume(&r.results[0].mesh) - 7.0e-9).abs() < 1e-15);
        }
        // and big objects get the precise way too, at the normal tolerance
        let r = go3(1, P_PRECISE, vec![(0, cube([0.0; 3], 2000.0, 0)), (1, cube([1000.0; 3], 2000.0, 100))]);
        assert_eq!((r.status, r.engine), (0, ENGINE_ROBUST));
        assert!((volume(&r.results[0].mesh) / 7.0e9 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn nested_parts_of_the_main_object_stay_apart() {
        // two groups inside the main object (they even overlap) and one cutter through both: two results, one per part,
        // never joined
        let p0 = cuboid([0.0, 0.0, 0.0], [2.0, 2.0, 2.0], 0);
        let p1 = cuboid([1.0, 0.0, 0.0], [2.0, 2.0, 2.0], 10);
        let cut = || cuboid([-1.0, -1.0, 1.5], [7.0, 4.0, 2.0], 100); // takes away everything above z 1.5
        for flags in [0, P_PRECISE] {
            let r = go3(1, flags, vec![(0, p0.clone()), (0, p1.clone()), (1, cut())]);
            assert_eq!(r.status, 0);
            let got = pieces(&r);
            assert_eq!(got.len(), 2, "flags {flags}: {got:?}");
            assert_eq!((got[0].0, got[0].1), (0, 0));
            assert_eq!((got[1].0, got[1].1), (1, 0));
            assert!(near(got[0].2, 6.0) && near(got[1].2, 6.0), "flags {flags}: {got:?}");
            assert!(all_closed(&r));
        }
        // intersection: a part the other object does not reach has no result
        let far = cuboid([10.0, 0.0, 0.0], [1.0, 1.0, 1.0], 20);
        let r = go3(2, 0, vec![(0, p0.clone()), (0, far), (1, cut())]);
        let got = pieces(&r);
        assert_eq!(got.len(), 1, "{got:?}");
        assert_eq!(got[0].0, 0);
        assert!(near(got[0].2, 2.0));
        // split: for every part what is left and the common piece, then the rest of the other object
        let r = go3(3, 0, vec![(0, p0), (0, cuboid([3.0, 0.0, 0.0], [2.0, 2.0, 2.0], 10)), (1, cut())]);
        let got = pieces(&r);
        let roles: Vec<(u32, u32)> = got.iter().map(|x| (x.0, x.1)).collect();
        assert_eq!(roles, vec![(0, 0), (0, 1), (1, 0), (1, 1), (NONE, 2)]);
        for (i, want) in [6.0, 2.0, 6.0, 2.0, 56.0 - 4.0].iter().enumerate() {
            assert!(near(got[i].2, *want), "split piece {i}: {got:?}");
        }
    }

    #[test]
    fn the_parts_of_another_object_are_joined_first() {
        // the cutter is two overlapping groups: the main object meets their union (x 0 to 3), not their common part
        let main = cuboid([0.0, 0.0, 0.0], [4.0, 2.0, 2.0], 0);
        let t1 = cuboid([0.0, -1.0, -1.0], [2.0, 4.0, 4.0], 100);
        let t2 = cuboid([1.0, -1.0, -1.0], [2.0, 4.0, 4.0], 200);
        for flags in [0, P_PRECISE] {
            let r = go3(2, flags, vec![(0, main.clone()), (1, t1.clone()), (1, t2.clone())]);
            assert!(near(volume(&r.results[0].mesh), 12.0), "intersect flags {flags}");
            let r = go3(1, flags, vec![(0, main.clone()), (1, t1.clone()), (1, t2.clone())]);
            assert!(near(volume(&r.results[0].mesh), 4.0), "subtract flags {flags}");
            assert!(all_closed(&r));
        }
    }

    #[test]
    fn overlapping_solids_in_one_mesh() {
        // what plugin 1.0 sent for a group with nested groups: all of them in one mesh. A body 4 x 4 x 4 and a frame
        // that goes into it; the cutter takes away everything above z 3. True result: the body up to z 3 (48) and the
        // part of the frame outside the body (4) = 52
        let body = cube([0.0; 3], 4.0, 0);
        let frame = cuboid([3.0, 0.5, 0.5], [2.0, 2.0, 2.0], 10);
        let mut one = body.clone();
        let base = one.pos.len() as u32;
        one.pos.extend(frame.pos.iter());
        for (i, t) in frame.tris.iter().enumerate() {
            one.tris.push([t[0] + base, t[1] + base, t[2] + base]);
            one.face.push(frame.face[i]);
        }
        let cut = || cuboid([-1.0, -1.0, 3.0], [10.0, 10.0, 10.0], 100);
        let precise = go3(1, P_PRECISE, vec![(0, one.clone()), (1, cut())]);
        assert_eq!((precise.status, precise.engine), (0, ENGINE_ROBUST));
        assert!(near(volume(&precise.results[0].mesh), 52.0), "precise: {}", volume(&precise.results[0].mesh));
        assert!(all_closed(&precise));
        let normal = go3(1, 0, vec![(0, one), (1, cut())]);
        println!("one mesh, normal way: status {} engine {} volume {:?}", normal.status, normal.engine, pieces(&normal));
        // sent as two parts of one object (plugin 1.1) the normal way is right too, and keeps them apart
        let parts = go3(1, 0, vec![(0, body), (0, frame), (1, cut())]);
        let got = pieces(&parts);
        assert!(near(got[0].2, 48.0) && near(got[1].2, 8.0), "{got:?}");
    }

    #[test]
    fn very_small_details_follow_the_weld_not_the_precise_way() {
        // a slot 0.00005 inch wide cut into a cube of 1 inch: with the normal weld (0.0001) the corners of the slot become
        // one and it is lost; with the weld and tolerance of "Optimize small models" it stays, in both ways
        let main = || cube([0.0; 3], 1.0, 0);
        let slot = || cuboid([0.4, -1.0, 0.5], [5e-5, 3.0, 1.0], 100);
        let want = 1.0 - 5e-5 * 1.0 * 0.5;
        for flags in [0, P_PRECISE] {
            let fine = go3_at(1, flags, 0.0015 / 1000.0, 1e-7, vec![(0, main()), (1, slot())]);
            assert_eq!(fine.status, 0);
            let v = volume(&fine.results[0].mesh);
            assert!((v - want).abs() < 1e-9, "flags {flags}: volume {v}, expected {want}");
            let coarse = go3(1, flags, vec![(0, main()), (1, slot())]);
            let lost = coarse.status != 0 || (volume(&coarse.results[0].mesh) - 1.0).abs() < 1e-9;
            assert!(lost, "flags {flags}: the slot should be lost at the normal weld");
        }
    }

    #[test]
    fn coplanar_and_touching_faces() {
        let a = || cube([0.0; 3], 2.0, 0);
        for flags in [0, P_PRECISE] {
            // a cutter flush with the top and the sides: half the cube goes
            let r = go3(1, flags, vec![(0, a()), (1, cuboid([0.0, 0.0, 1.0], [2.0, 2.0, 1.0], 100))]);
            assert!(near(volume(&r.results[0].mesh), 4.0) && all_closed(&r), "flush cut, flags {flags}");
            // two cubes touching face to face: one solid of 16
            let r = go3(0, flags, vec![(0, a()), (1, cube([2.0, 0.0, 0.0], 2.0, 100))]);
            assert_eq!(r.results.len(), 1);
            assert!(near(volume(&r.results[0].mesh), 16.0) && all_closed(&r), "face to face, flags {flags}");
            // touching on a face only: their intersection has no volume
            let r = go3(2, flags, vec![(0, a()), (1, cube([2.0, 0.0, 0.0], 2.0, 100))]);
            assert!(r.status == 1 || pieces(&r).iter().all(|x| x.2.abs() < 1e-9), "touching intersection, flags {flags}");
            // two cubes touching along an edge: the union keeps both volumes
            let r = go3(0, flags, vec![(0, a()), (1, cube([2.0, 2.0, 0.0], 2.0, 100))]);
            assert_eq!(r.status, 0);
            assert!(near(pieces(&r).iter().map(|x| x.2).sum::<f64>(), 16.0), "edge to edge, flags {flags}");
        }
    }

    #[test]
    fn non_manifold_input() {
        // one mesh of two cubes that share only an edge (an edge with four faces): read as a triangle soup
        let mut m = cube([0.0; 3], 2.0, 0);
        let other = cube([2.0, 2.0, 0.0], 2.0, 10);
        let base = m.pos.len() as u32;
        m.pos.extend(other.pos.iter());
        for (i, t) in other.tris.iter().enumerate() {
            m.tris.push([t[0] + base, t[1] + base, t[2] + base]);
            m.face.push(other.face[i]);
        }
        let mut welded = weld_mesh(&m, 1e-4);
        clean(&mut welded);
        let (_, soup) = solid(&welded, &mut Faces::default()).expect("readable");
        println!("two cubes sharing an edge: read as a triangle soup: {soup}");
        for (flags, engines) in [(0, [ENGINE_EXACT, ENGINE_MIXED]), (P_PRECISE, [ENGINE_ROBUST, ENGINE_ROBUST])] {
            let r = go3(1, flags, vec![(0, m.clone()), (1, cuboid([-1.0, -1.0, 1.0], [10.0, 10.0, 5.0], 100))]);
            assert_eq!(r.status, 0, "flags {flags}");
            assert!(engines.contains(&r.engine), "flags {flags}: engine {}", r.engine);
            assert!(near(pieces(&r).iter().map(|x| x.2).sum::<f64>(), 8.0), "flags {flags}: {:?}", pieces(&r));
        }
    }

    #[test]
    fn wrong_input_is_an_explicit_failure() {
        let a = || cube([0.0; 3], 2.0, 0);
        let b = || cube([1.0; 3], 2.0, 100);
        // not a robo boolean file, unknown flags, cut short
        assert!(parse(b"RBB9\0\0\0\0").is_err());
        let mut bad_flags = pack3(1, 0, 0.0015, 1e-4, &[(0, a()), (1, b())]);
        bad_flags[8] = 0x80;
        assert!(parse(&bad_flags).is_err());
        let whole = pack3(1, 0, 0.0015, 1e-4, &[(0, a()), (1, b())]);
        assert!(parse(&whole[..whole.len() - 3]).is_err());
        // requests that make no sense: status 3, nothing built
        assert_eq!(go3(7, 0, vec![(0, a()), (1, b())]).status, 3, "unknown operation");
        assert_eq!(go3(1, 0, vec![(0, a())]).status, 3, "one object only");
        assert_eq!(go3(1, 0, vec![(0, a()), (0, b())]).status, 3, "no other object");
        assert_eq!(go3(3, 0, vec![(0, a()), (1, b()), (2, b())]).status, 3, "split with two other objects");
        assert_eq!(go3_at(1, 0, 0.0015, 0.0, vec![(0, a()), (1, b())]).status, 3, "no weld");
        assert_eq!(go3_at(1, 0, f64::NAN, 1e-4, vec![(0, a()), (1, b())]).status, 3, "no tolerance");
        // an object that cannot be closed into a solid: status 2 and which mesh
        let flat = Mesh { pos: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], tris: vec![[0, 1, 2]], face: vec![7] };
        let r = go3(1, 0, vec![(0, a()), (1, flat)]);
        assert_eq!((r.status, r.detail), (2, 1));
    }

    #[test]
    fn each_protocol_is_answered_in_its_own_way() {
        let a = || cube([0.0; 3], 2.0, 0);
        let b = || cube([1.0; 3], 2.0, 100);
        let r3 = go3(1, P_PRECISE, vec![(0, a()), (1, b())]);
        let bytes = answer_bytes(&r3, 3);
        assert_eq!(&bytes[0..4], b"RBR2");
        let word = |i: usize| u32::from_le_bytes(bytes[4 + 4 * i..8 + 4 * i].try_into().unwrap());
        assert_eq!((word(0), word(3), word(4), word(5), word(6)), (0, ENGINE_ROBUST, 1, 0, 0)); // status, engine, results, part, role
        let r2 = go(1 | PRECISE, vec![a(), b()]);
        let bytes = answer_bytes(&r2, 2);
        assert_eq!(&bytes[0..4], b"RBR1");
        assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()), 1); // results, right after the holes
        assert!(near(volume(&r2.results[0].mesh), 7.0));
        // the protocol of a file that cannot be read is guessed from its first bytes (a missing file: protocol 2)
        assert_eq!(version_of("no such file"), 2);
    }

    // The normal and the precise way on the same objects: time and volume, side by side.
    // cargo test --release compare_ways -- --ignored --nocapture
    #[test]
    #[ignore]
    fn compare_ways() {
        let sphere = |r: f64, segments: i32, x: f64, first: u32| {
            let mut m = export(&Manifold::sphere(r, segments), None);
            for p in &mut m.pos {
                p[0] += x;
            }
            m.face = (0..m.tris.len() as u32).map(|i| first + i).collect();
            m
        };
        let names = ["union", "subtract", "intersect", "split"];
        println!("| objects | operation | normal: time, volume | precise: time, volume | difference |");
        println!("|---|---|---|---|---|");
        let cases: Vec<(&str, Vec<(u32, Mesh)>)> = vec![
            ("2 cubes", vec![(0, cube([0.0; 3], 2.0, 0)), (1, cube([1.0; 3], 2.0, 100))]),
            ("2 spheres r 1, 96 seg", vec![(0, sphere(1.0, 96, 0.0, 0)), (1, sphere(1.0, 96, 0.73, 100_000))]),
            ("2 spheres r 1, 256 seg", vec![(0, sphere(1.0, 256, 0.0, 0)), (1, sphere(1.0, 256, 0.7, 1_000_000))]),
            ("sphere r 0.01, 96 seg, small", vec![(0, sphere(0.01, 96, 0.0, 0)), (1, sphere(0.01, 96, 0.0073, 100_000))]),
        ];
        for (name, meshes) in &cases {
            let small = name.ends_with("small");
            let (tolerance, weld) = if small { (0.0015 / 1000.0, 1e-7) } else { (0.0015, 1e-4) };
            for op in 0..4u32 {
                let mut cells = Vec::new();
                let mut vols = Vec::new();
                for flags in [0, P_PRECISE] {
                    let t = std::time::Instant::now();
                    let r = go3_at(op, flags, tolerance, weld, meshes.clone());
                    let v: f64 = pieces(&r).iter().map(|x| x.2).sum();
                    cells.push(format!("{:.3} s, {:.9}", t.elapsed().as_secs_f64(), v));
                    vols.push(v);
                }
                let diff = (vols[1] - vols[0]).abs() / vols[1].abs().max(1e-30);
                println!("| {name} | {} | {} | {} | {:.2e} |", names[op as usize], cells[0], cells[1], diff);
            }
        }
    }
}
