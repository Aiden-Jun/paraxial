# Interface redesign

Approved 2026-12-29. Replaces the "Interface" section of the 2026-12-23 design.

**Why:** the old page read like a plain report. The page's job is to show where a photo
was taken and let the person judge whether to believe it. Changed while building: no logo,
just the name as text in a new font, animations while searching, and a case file look
with the photo still large.

**Approaches:** build around the photo (picked: the evidence is in it), or a full-screen
map (stronger for browsing places, but hides the reasons).

**Design**
- Opening: a large turning globe made of dots is the drop target.
- Searching: the globe's dots fly apart and form the photo as a halftone. A lens roams over it in
  full colour and visits each sign once signs are read; signs get outlines. A smaller
  globe spins beside it, above one line naming the current step.
- Result: the lens opens to the whole photo. The globe turns to the answer, then gives
  way to the map. Place name as headline, evidence for and against below. Labels
  with arrows point at the evidence in the photo, and pointing at a clue in the list ties
  a red string from it to its place in the photo.
- Other places: choosing one moves the map and swaps the evidence.
- It all happens in a manila folder on a desk. Dropping a photo opens the cover; the
  photo is clipped on the wide left side and the report is the sheet on the right, with
  folder tabs for evidence, possible places and steps. Match strength is a stamp.
- Offline, the globe stays in place of the map.
- Look: manila, white paper and a dark green desk. American Typewriter for the name and
  headlines, Avenir Next for text, blue for marks on photo and map, red for the stamp. One column on phones.
- Reduced motion: no roaming, spinning or rearranging.

**Limits:** plain HTML, CSS and JavaScript, no new dependencies or web fonts. The analysis
gains one step that locates each clue in the photo; it is only for display and never
changes the answer. A failing map must never hide the evidence.

**Builder's calls:** the globe's dots are GeoNames populated places, so empty regions such
as the Sahara are blank. A result has its own address (`/#id`) so a reload keeps it.
