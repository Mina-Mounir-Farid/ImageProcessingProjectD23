# Annotator Instructions (timed annotation)

Thank you for helping. The session takes about 30–40 minutes. Only a pseudonymous ID (A1, A2, …) is recorded. No personal data is stored, and you may stop at any time.

## What to annotate
- Each screen shows one image with a **magenta crosshair** on the target object. The status bar names the object's category.
- Produce a mask that covers **the whole visible part of that object**:
  - Do not include objects in front of it (occluders) or behind it.
  - If the object is split into pieces by an occluder, cover the visible pieces you can.
- Aim for COCO-style precision: follow the outline closely, but sub-pixel perfection is not needed.
- Work at a normal, careful pace. There is no reward for rushing. Accept when you would be satisfied submitting the mask to a dataset.

## Modes
**Manual polygon**
- Left-click the outline vertex by vertex.
- `u` / Backspace removes the last vertex; `r` clears all vertices.
- `a` / Enter closes the polygon and accepts it (at least 3 vertices).

**SAM 2 tool**
- Left-click puts a point on the object. Right-click puts a point on the background (removes wrong areas). Drag draws a box around the object.
- `m` cycles the alternative masks after a single click.
- `u` undoes the last prompt; `r` resets.
- `a` / Enter accepts the blue mask.

Both modes:
- `s` skips an object that cannot be annotated, e.g. the target is unclear.
- `q` saves and quits. Re-running the same command resumes where you stopped.

## Procedure
1. **Practice** (not analysed): run your schedule's practice steps in both modes until you're comfortable.
2. **Timed sets**: run the two steps of your schedule **in the given order**. Each object's timer starts when it appears and stops when you accept. Take breaks only on the start screen or between objects.
3. Don't discuss the objects with other annotators until everyone has finished.

Your schedule is printed by `python -m annotool.data.make_timing_tasks` and stored in `data/subset/timing_tasks.json → schedule`. Each step is a pair `[set, mode]`:
```powershell
python -m annotool.tool.annotate --annotator A1 --set practice --mode polygon
python -m annotool.tool.annotate --annotator A1 --set practice --mode sam
python -m annotool.tool.annotate --annotator A1 --set S1 --mode polygon   # example: A1's first timed step
python -m annotool.tool.annotate --annotator A1 --set S2 --mode sam       # example: A1's second timed step
```
