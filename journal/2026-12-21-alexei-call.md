# Call with Alexei Alexandrovich, 21 December 2026

About 41 minutes. Source: Avoma recording "Dan / Alexei: sports vision chat". The transcript has no speaker names; speakers were told apart by what they said. Customer details from the call are left out of this note.

## What Alexei has built
- A single-camera pipeline for several sports: find players, mask them, track them, place them on the field with a homography from a field-line model, and rebuild each body in 3D with Meta's SAM 3D Body. It ran outside Roboflow.
- His own visionary project: offside detection in soccer from one camera, using the same parts.
- Tracking: McByte tracker on segmentation masks, frame by frame. He says masks hold identity through crossings much better than boxes.
- Player identity: read the shirt number where visible and attach it to the track.

## What he said about Roboflow
- Workflows can do tracking with masks and the field homography. They cannot do 3D reconstruction yet.
- SAM 3D Body is not in Roboflow. He asked about six months ago and was told there were not enough use cases. He thinks interest has grown.
- Custom blocks with their own data types and a custom UI should be possible, and easier now that Roboflow has apps.
- For a visionary project: use Roboflow as much as possible, list what could not be done in it, and propose or mock the missing pieces. "We move fast", so a good proposal gets picked up.
- Model questions go to the models team channels in Slack (team models, discuss models).
- Leo is leading an initiative where anyone drops in broadcast footage and gets a result. It started with licence plates and PPE; Alexei thinks sports is next.

## Use cases, in his view
- Most valuable in money terms: recruitment and scouting, analysing a player's movement anywhere without sending scouts.
- Social media: these posts tend to go viral. Trainers could use a breakdown of good mechanics.
- A simpler product people would pay for: upload clips, get your highlights (every touch of the ball), with no 3D.
- A pro team he showed 3D to was not interested: too much work for the benefit, they wanted a simpler quick win.
- There is a push to get similar precision from one camera. Many facilities already have several cameras, though not broadcast quality.
- A friend of Roboflow ("Astrid" on X) is building a lab to improve 3D pose on hard movements: gymnastics, ballet, skiing.

## Promised
- Alexei: send pointers to his code and techniques by end of day 21 December (the code is personal, not in the Roboflow org, untouched for a month or two); the recording of his visionary session; the link to Astrid's work.
- Alexei offered to help build the drop-in-a-clip pipeline, though he is busy with a customer project.
- Dan: try SAM 3D Body; talk to Leo; point out the gaps that stopped this running in a Workflow.

## Checked afterwards
- The local inference install has `roboflow_core/segment_anything3_3d_objects@v1` (SAM 3D Objects). There is no SAM 3D Body block, which matches what Alexei said. No McByte block either.
- What Dan told Alexei about the project's state was partly ahead of the facts: the camera solve is not in a Workflow yet. In Workflows today are the cut detector (three forms) and the earlier local prototype (triangulation, leg metrics, projecting the skeleton). Shot splitting used a script and by-eye work, not mainly LLMs.
