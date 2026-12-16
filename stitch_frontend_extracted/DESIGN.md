---
name: Orbital Telemetry HUD
colors:
  surface: '#0f131d'
  surface-dim: '#0f131d'
  surface-bright: '#353944'
  surface-container-lowest: '#0a0e18'
  surface-container-low: '#171b26'
  surface-container: '#1c1f2a'
  surface-container-high: '#262a35'
  surface-container-highest: '#313540'
  on-surface: '#dfe2f1'
  on-surface-variant: '#bac9cc'
  inverse-surface: '#dfe2f1'
  inverse-on-surface: '#2c303b'
  outline: '#849396'
  outline-variant: '#3b494c'
  surface-tint: '#00daf3'
  primary: '#c3f5ff'
  on-primary: '#00363d'
  primary-container: '#00e5ff'
  on-primary-container: '#00626e'
  inverse-primary: '#006875'
  secondary: '#ffb95f'
  on-secondary: '#472a00'
  secondary-container: '#ee9800'
  on-secondary-container: '#5b3800'
  tertiary: '#a8ffd2'
  on-tertiary: '#003824'
  tertiary-container: '#5be9ad'
  on-tertiary-container: '#006645'
  error: '#ffb4ab'
  on-error: '#690005'
  error-container: '#93000a'
  on-error-container: '#ffdad6'
  primary-fixed: '#9cf0ff'
  primary-fixed-dim: '#00daf3'
  on-primary-fixed: '#001f24'
  on-primary-fixed-variant: '#004f58'
  secondary-fixed: '#ffddb8'
  secondary-fixed-dim: '#ffb95f'
  on-secondary-fixed: '#2a1700'
  on-secondary-fixed-variant: '#653e00'
  tertiary-fixed: '#6ffbbe'
  tertiary-fixed-dim: '#4edea3'
  on-tertiary-fixed: '#002113'
  on-tertiary-fixed-variant: '#005236'
  background: '#0f131d'
  on-background: '#dfe2f1'
  surface-variant: '#313540'
typography:
  headline-xl:
    fontFamily: Space Grotesk
    fontSize: 40px
    fontWeight: '700'
    lineHeight: 48px
    letterSpacing: -0.03em
  headline-lg:
    fontFamily: Space Grotesk
    fontSize: 30px
    fontWeight: '600'
    lineHeight: 38px
    letterSpacing: -0.02em
  headline-lg-mobile:
    fontFamily: Space Grotesk
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
    letterSpacing: -0.01em
  headline-md:
    fontFamily: Space Grotesk
    fontSize: 20px
    fontWeight: '600'
    lineHeight: 28px
    letterSpacing: -0.01em
  body-lg:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: '400'
    lineHeight: 24px
  body-md:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '400'
    lineHeight: 20px
  body-sm:
    fontFamily: Inter
    fontSize: 12px
    fontWeight: '400'
    lineHeight: 18px
  label-lg:
    fontFamily: JetBrains Mono
    fontSize: 13px
    fontWeight: '500'
    lineHeight: 18px
    letterSpacing: 0.04em
  label-md:
    fontFamily: JetBrains Mono
    fontSize: 11px
    fontWeight: '500'
    lineHeight: 16px
    letterSpacing: 0.06em
  label-sm:
    fontFamily: JetBrains Mono
    fontSize: 10px
    fontWeight: '600'
    lineHeight: 14px
    letterSpacing: 0.08em
rounded:
  sm: 0.125rem
  DEFAULT: 0.25rem
  md: 0.375rem
  lg: 0.5rem
  xl: 0.75rem
  full: 9999px
spacing:
  gutter: 1rem
  margin: 1rem
  space-xs: 0.25rem
  space-sm: 0.5rem
  space-md: 0.75rem
  space-lg: 1.25rem
  space-xl: 2rem
---

## Brand & Style

The design system embodies the calculated precision of an aerospace mission command console crossed with the refined ergonomics of a next-generation intelligence workstation. Designed for defense analysts, remote sensing scientists, and autonomy engineers, the aesthetic projects uncompromised technical rigor, hyper-focused situational awareness, and instantaneous cognitive parsing.

The design movement combines **Technical Glassmorphism** with **Aerospace Data-Dense HUD** paradigms:
- High-contrast telemetry overlays suspended above deep-space optical and multi-spectral raster viewports.
- Razor-sharp hairline micro-borders and directional glow fields indicating live streaming sensor state and sensor fusion inferences.
- Purpose-driven density: generous spatial framing around complex operational canvases, coupled with ultra-compact tactical utility clusters and status displays.

## Colors

The palette is engineered specifically for prolonged nocturnal mission operations and visual parsing of high-resolution SAR, multispectral, and optical satellite imagery.

- **Background & Canvas:**
  - Base Deep Space: `#0B0F19` (Canvas foundation)
  - Surface Obsidian: `#0F172A` (Panels, sidebars, dock housings)
  - Surface Elevated: `#1E293B` (Flyouts, inspection cards, inspector trays)
  - Micro-Borders & Dividers: `#1E293B` (Base structure), `#334155` (Active/Hover states)

- **Sensory & Telemetry Spectrum:**
  - **Electric Cyan (`#00E5FF` / `#38BDF8`):** Optical feeds, agentic AI query states, crosshairs, active selection bounding boxes.
  - **Solar Amber (`#F59E0B` / `#FB923C`):** Synthetic Aperture Radar (SAR), microwave scatterometry, thermal anomalies.
  - **Emerald Neon (`#10B981`):** Normalized Difference Vegetation Index (NDVI), nominal system health, verified target tracks.
  - **Crimson / Coral (`#EF4444` / `#F43F5E`):** Critical change detection alerts, surface displacement warnings, optical saturation anomalies.

Maintain high tonal separation: text and critical analytical glyphs must sit cleanly above `#0F172A` and `#1E293B` with contrast ratios exceeding 7:1.

## Typography

Typography prioritizes tabular precision, spatial scanning, and structural hierarchy:

- **Space Grotesk** serves as the primary structural display face. Its geometric, slightly technical construction delivers high visual authority on situational dashboards, AOI (Area of Interest) titles, and mission module headers.
- **Inter** handles narrative natural language processing (NLP) chat responses, agent reasoning traces, metadata descriptions, and analytical briefings.
- **JetBrains Mono** governs all raw geospatial metadata: coordinates (MGRS, WGS84, EPSG codes), UTC timestamps, nadir angles, ground sample distances (GSD), polarization channels (VV/VH), and confidence scores. All mono labels enforce tabular numbers (`tnum`) and slashed zeros for immediate, zero-ambiguity readability.

## Layout & Spacing

The layout philosophy uses an **Integrated Viewport HUD System** engineered for dual-purpose usage: expansive mapping canvases coupled with floating telemetry panels.

- **Grid Architecture:** 
  - Standard desktop workflows use an asymmetric multi-pane viewport: fixed tactical navigation bar (64px), collapsable agent prompt/intelligence inspector dock (360px–420px), floating floating HUD overlays (top and bottom corners), and a maximized webGL canvas viewport.
  - Multi-column data panels follow a tight 12-column sub-grid with `1rem` gutters for high-density telemetry readouts.
- **Form Factors & Responsive Adapters:**
  - **Desktop (1440px+):** Full multi-pane workstation layout with pinned inspector trays, real-time timeline scrubber, and concurrent quad-split multi-spectral comparisons.
  - **Tablet/Tactical Terminal (768px - 1439px):** Inspector slides over canvas as an expandable glass sheet; bottom timeline collapses into a swipeable drawer.
  - **Field Device / Mobile (< 768px):** Viewport switches to a single-focus state. Telemetry metrics collapse into a sticky top status bar, while satellite prompt interactions shift into a bottom sliding modal sheet.

## Elevation & Depth

Visual separation does not rely on drop shadows, which muddy geospatial imagery. Depth is achieved via **Surface Opacity, Hairline Ghost Borders, and Backdrop Filters**:

- **Ground Level (Elevation 0):** Map viewport, raw orthomosaics, and point-cloud canvases rendered edge-to-edge.
- **Docked Structural Panels (Elevation 1):** Solid `#0F172A` with a 1px right or left border in `#1E293B`.
- **Floating HUD Overlays & Modals (Elevation 2):** Semi-translucent `#0F172A` at 82% opacity with `backdrop-filter: blur(12px)` and a 1px perimeter outline of `#334155`.
- **Active Focus & Agent Attention Highlights (Elevation 3):** Glowing perimeter borders using primary electric cyan with an exterior 1px neon falloff: `box-shadow: 0 0 12px rgba(0, 229, 255, 0.25)`.
- **Popovers & Contextual Reticles:** Instantaneous, razor-sharp 1px outer stroke of `#38BDF8` with dark opaque backing `#0B0F19` to guarantee absolute legibility over bright cloud or snow imagery.

## Shapes

The design system adopts a **Precision Soft (`1`)** shape language:
- Primary containers, data tables, tactical inspector panels, and imagery cards utilize a compact `0.25rem` (4px) corner radius, reinforcing an instrumental, avionic hardware aesthetic.
- Floating badges, modal containers, and interactive chips use `0.5rem` (8px).
- Status indicators, track pips, and sensor category pills retain squared-off or subtly rounded edges rather than organic circular pills, preventing any visual drift toward consumer-grade casual styling.

## Components

### Buttons
- **Primary Telemetry Action:** Solid Electric Cyan background (`#00E5FF`), deep obsidian text (`#0B0F19`), font `JetBrains Mono` 11px uppercase bold. Hover triggers subtle glow `0 0 16px rgba(0,229,255,0.4)`.
- **Secondary / HUD Button:** Dark glass background (`rgba(15,23,42,0.85)`), 1px border of `#334155`, text in `#E2E8F0`. Hover shifts border to `#38BDF8` with cyan text.
- **Tactical Utility Icon Button:** Square 32x32px buttons with hairline borders, containing vector telemetry icons (pan, zoom, measure, polygon crop, spectral split).

### Chips & Tactical Badges
- Used for sensor modes (`OPTICAL: 0.3m`, `SAR: SLC`, `SWIR: B12`), satellite platform identifiers (`SENTINEL-2`, `WORLDVIEW-3`), and confidence scores.
- Structure: 1px border corresponding to modality color (e.g., `#F59E0B` for SAR) with a 10% tint background of the same tone. Displayed in `JetBrains Mono` 10px uppercase with letter-spacing `0.08em`.

### Input Fields & Agent Prompt Bars
- **Agent Command Bar:** Floating glass capsule across the lower-center canvas viewport. Frosted background (`#0F172A` at 90% opacity), 1px border `#334155`. Includes prefix badge indicating active AI model state, a command prompt text area with `Inter` 14px, and shortcut action keys rendered in micro-monospaced badges (`⌘K`).
- Focus state instantly transitions the 1px border to Electric Cyan (`#00E5FF`) with zero exterior focus ring.

### Cards & Inspector Modules
- Used for detected target manifests, temporal comparison windows, and multispectral band switchers.
- Base background `#0F172A`, 1px boundary `#1E293B`. Card headers feature `Space Grotesk` 14px bold accompanied by coordinate metadata in `JetBrains Mono` 10px right-aligned.

### Checkboxes & Toggle Switches
- Checkboxes are 14x14px square boxes with a 1px border of `#475569`. When selected, they fill with `#00E5FF` displaying a sharp dark check mark.
- Layer visibility toggles feature eye icons that illuminate in modality-specific hues when layers are visible.

### Geospatial Reticles & Bounding Boxes
- Detection polygons and AOI bounding boxes are rendered with 1px crisp lines in `#00E5FF` (optical), `#F59E0B` (radar), or `#EF4444` (anomalies). Corner ticks extend 4px outward with floating mono labels displaying detection confidence (e.g., `VESSEL CONF: 98.4%`).