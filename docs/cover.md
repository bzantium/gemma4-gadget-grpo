# Post cover

The post's cover (`img/posts/20261231/cover.png` in the blog) is an AI-generated image: the model
as a small robot pilot whose green box car (the B4 gadget) has crossed the red strip and stopped at
the blue wall, squinting over the wall at a contraption it never practiced. The code-drawn
candidates from `analysis/cover.py` stay here as alternates: `docs/figures/cover_candidate_{a,b,c}.png`
(A was the cover before this one).

- **Model:** `gemini-3.1-flash-image` on Vertex AI, 16:9 at 2K, no reference image; center-cropped
  to 16:9 and scaled to 1600x900. Script: `scripts/cover_pilot.py` (`gen`, `finish`).
- **Cost:** 9 calls at the USD 0.067 list price per image, about USD 0.60 in all: 3 first candidates
  (car, workbench, practiced track vs new contraption), 2 retries of the third after the reference
  image produced a flat graphic, then 4 tries of the chosen idea with the pilot's hands on the
  controls; the last one is the cover.
- **Checks:** no text or logos; reads at 400 px; one fresh reader per candidate and one for the
  final (reads as a robot piloting the car; "puzzled" reads only partly at thumbnail size).

Prompt of the final image:

```text
A photograph of a hand-made tabletop diorama with a small clay character, not a flat graphic.
Strict side view of a small stage like a 2D physics simulator, split in the middle by a bright blue wall that is only a little taller than the cart, so the seated character's head rises above the top of the wall. Left half, the practiced track: a light gray floor with a thin red strip and faint worn wheel marks, and a long green box on two orange motor wheels parked right against the blue wall, its job done. The character sits in a small driver seat on top of the green cart and is clearly its pilot: one mitten hand firmly grips a small round wooden steering wheel mounted on a short column in front of it, the other hand rests on a little brass control lever beside the seat. Its body faces forward in the driving position, but its head is turned to look over the top of the blue wall down at the strange contraption beyond it, tilted strongly to one side like a confused puppy, its two oval eyes uneven (one squinting smaller), clearly puzzled. We see the face in three-quarter profile looking toward the contraption, not at the camera. Right half, beyond the wall, is an unfamiliar contraption it has never seen: a tall green block balanced on a dark gray pedestal, a big orange ball, a slanted green plank, and a small bright blue tile far away on the floor. Backdrop: a painted soft coral-pink wall.
The pilot is one small original character that stands for an AI model: a rounded soft-cube head of off-white glazed ceramic with a dark smoked-glass face plate showing only two simple glowing warm-white oval eyes, a short stubby antenna with a little round tip, a compact matte graphite-gray body, small mitten hands. It wears a worn brown leather aviator cap with brass goggles pushed up on its forehead. It is an original design and must not look like any famous robot, mascot or cartoon character.
The gadget pieces are flat thick wooden shapes painted in solid simulator colors: a saturated green box, round saturated orange wheels with a small white hub dot, a thin red strip lying on a light gray floor, and a bright blue goal.
Look: a hand-made tabletop diorama photographed with a real camera. Painted plywood and thick cut-cardboard pieces with matte acrylic paint, visible brush strokes, slightly rough cut edges, a small sculpted clay character, soft directional daylight from the left with gentle real shadows. Tactile, warm and detailed, like a stop-motion film set. Not glossy CGI, not a vector illustration, no neon glow, no lens flare.
Absolutely no text, letters, numbers, signs, labels, logos, icons or symbols anywhere in the picture, including on the character, the paper and the props. Wide 16:9 composition with the main subject large and centered and clear space at the edges, so it still reads as a small thumbnail.
```
