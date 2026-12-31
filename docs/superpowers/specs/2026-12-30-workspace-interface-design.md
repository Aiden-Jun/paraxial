# Workspace interface

2026-12-30. Replaces the look and layout in the 2026-12-29 interface design. How photos are
analyzed doesn't change.

**Why:** the case file theme (folder, stamp, string, typewriter type) read as cartoonish.
The page should look like professional analysis software, in the manner of Palantir's.

**What was taken from Palantir:** its Map app (dark, subject fills the screen, selection
panel on the right, underlined tabs, label and value rows, dark map labels with a coloured
icon) and Blueprint, its open source design system (grays, blue and red, 4px spacing,
14px system type, 30px controls). Colours follow its rule: blue for the main action and
selection, red for problems. Blueprint itself is not a dependency.

**Approaches:** rebuild the layout as a workspace (picked); recolour the folder (keeps the
theme); full-screen map with floating panels (shrinks the photo that holds the evidence).

**Design**
- Bar on top: name, photo file name, Stay offline, New photo. Photo fills the left. Panel on
  the right: map, answer, tabs. Credits in a thin bar at the bottom.
- Opening: the dotted globe is the drop area; the panel holds the prompt.
- Searching: the photo is visible throughout, clues are outlined as they are found, and the
  panel lists every step as waiting, running or finished with its time.
- Result: match strength is a plain label. Pointing at a clue highlights it in the photo and
  joins the two with a thin straight line.
- Map tiles keep their source and are darkened in the page.
- One column on phones. Reduced motion stops the globe and all animation.

**Limits:** plain HTML, CSS and JavaScript, no new dependencies or web fonts. A failing map
must never hide the evidence.

## Finding places (same day)

No new models, downloads or outside services; sign text still never leaves the Mac.

- **Signs suggest places.** Town names are looked up in the GeoNames files on disk. Prices,
  phone codes, web addresses, postcodes and Chinese script give country hints
  (`clues/hints.py`).
- **GeoCLIP** averages crops across the whole photo, and also scores how well the photo fits
  every suggested place, whoever suggested it.
- **Ranking:** neutral ratings count as nothing, repeated weak ratings fade, clues shared by
  every place no longer lift poor guesses, and a street answer needs map matches close
  together.
- Weights are still set by hand and match strength is still uncalibrated.
