# PagedAttention trace viewer

Play a recorded cache trace and inspect page ownership as requests run. The bundled comparison shows the measured Qwen batch and the simulated reserve-max policy on the same workload. Use **Open trace** or **Add comparison** to load your own JSON output. Comparison files must describe the same requests, schedule, and total cache slot budget.

From this directory, use Bun to install the pinned dependencies and start Vite.

```sh
bun install --frozen-lockfile
bun run dev
```

Use `bun run dev:host` when accessing the dev server through a forwarded port or from another device.

Run `bun run check` for Svelte and TypeScript checks. `bun run build` writes a static site to `dist/`, and `bun run preview` serves that build locally. Playback and file import run in the browser.

The viewer validates workload and trace files against the shared [schemas](../bench/workloads/) before rendering. Select a request to highlight its pages or select a page to see its owner and occupancy at the current tick. Each comparison pane uses the page size recorded in its own trace.
