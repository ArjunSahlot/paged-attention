<script lang="ts">
  import { onMount } from 'svelte';
  import TracePanel from './TracePanel.svelte';
  import { cursorAtTick, parseTrace, sameWorkload, traceTicks } from './trace';
  import type { Trace } from './trace';

  let primary = $state.raw<Trace | null>(null);
  let comparison = $state.raw<Trace | null>(null);
  let primaryInput: HTMLInputElement;
  let comparisonInput: HTMLInputElement;
  let loadingDemo = $state(true);
  let importing = $state(false);
  let error = $state('');
  let notice = $state('');
  let cursor = $state(0);
  let playing = $state(false);
  let speed = $state(1);
  let ticks = $derived(traceTicks([primary, comparison].filter((trace): trace is Trace => trace !== null)));
  let last = $derived(Math.max(0, ticks.length - 1));
  let index = $derived(Math.min(cursor, last));
  let tick = $derived(ticks[index] ?? 0);

  $effect(() => {
    if (!playing) return;
    const timer = setInterval(() => {
      cursor = Math.min(cursor + 1, last);
      if (cursor === last) playing = false;
    }, 600 / speed);
    return () => clearInterval(timer);
  });

  async function readFixture(name: string, signal: AbortSignal): Promise<Trace> {
    const response = await fetch(`${import.meta.env.BASE_URL}${name}`, { signal });
    if (!response.ok) throw new Error(`Cannot read ${name}`);
    return parseTrace(await response.json());
  }

  onMount(() => {
    const controller = new AbortController();
    Promise.allSettled([
      readFixture('demo-paged.json', controller.signal),
      readFixture('demo-reserve-max.json', controller.signal),
    ]).then(([demo, baseline]) => {
      if (controller.signal.aborted) return;
      loadingDemo = false;
      if (primary || importing) return;
      if (demo.status === 'fulfilled') {
        primary = demo.value;
        if (baseline.status === 'fulfilled' && sameWorkload(demo.value.workload, baseline.value.workload)) {
          comparison = baseline.value;
        }
      } else {
        notice = 'No bundled trace is available. Open a trace exported by the benchmark runner.';
      }
    });
    return () => controller.abort();
  });

  async function importTrace(event: Event, target: 'primary' | 'comparison') {
    const input = event.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (!file) return;

    importing = true;
    error = '';
    notice = '';
    try {
      const trace = parseTrace(JSON.parse(await file.text()));
      if (target === 'comparison') {
        if (!primary || !sameWorkload(primary.workload, trace.workload)) {
          throw new Error('Comparison traces must use the same workload and cache budget.');
        }
        const previousTick = tick;
        comparison = trace;
        cursor = cursorAtTick(ticks, previousTick);
      } else {
        primary = trace;
        if (comparison && !sameWorkload(trace.workload, comparison.workload)) {
          comparison = null;
          notice = 'The previous comparison used a different workload. You can open a matching comparison trace.';
        }
        cursor = 0;
      }
      playing = false;
    } catch (failure) {
      error = `Could not open ${file.name}. ${failure instanceof Error ? failure.message : 'Invalid trace'}`;
    } finally {
      importing = false;
    }
  }

  function seek(position: number) {
    playing = false;
    cursor = Math.min(last, Math.max(0, position));
  }

  function togglePlayback() {
    if (!playing && index === last) cursor = 0;
    playing = !playing;
  }

  function removeComparison() {
    const previousTick = tick;
    comparison = null;
    playing = false;
    cursor = cursorAtTick(ticks, previousTick);
  }
</script>

<header class="app-header">
  <div class="shell header-inner">
    <div class="brand">
      <span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i><i></i></span>
      <span>PagedAttention</span>
    </div>
    <div class="file-actions">
      <button type="button" class="quiet-button" disabled={!primary || importing} onclick={() => comparisonInput.click()}>{comparison ? 'Replace comparison' : 'Add comparison'}</button>
      <button type="button" class="primary-button" disabled={importing} onclick={() => primaryInput.click()}>{importing ? 'Opening…' : 'Open trace'}</button>
      <input type="file" accept=".json,application/json" hidden bind:this={primaryInput} onchange={(event) => importTrace(event, 'primary')} />
      <input type="file" accept=".json,application/json" hidden bind:this={comparisonInput} onchange={(event) => importTrace(event, 'comparison')} />
    </div>
  </div>
</header>

<main class="shell content">
  <div class="heading">
    <h1>KV cache trace viewer</h1>
    {#if primary}
      <p class="workload-title">{primary.workload.title}</p>
      <p class="workload-meta">{primary.workload.requests.length} requests · {primary.workload.pageCount} pages · {primary.workload.pageSize} slots per page</p>
    {:else}
      <p class="workload-title">Inspect request lifecycles and cache page ownership.</p>
    {/if}
  </div>

  {#if error}<p class="notice error" role="alert">{error}</p>{/if}
  {#if notice}<p class="notice" role="status">{notice}</p>{/if}

  {#if primary}
    <div class="playback" role="group" aria-label="Trace playback">
      <div class="transport">
        <button type="button" class="transport-button" aria-label="Previous tick" title="Previous tick" disabled={index === 0} onclick={() => seek(index - 1)}>‹</button>
        <button type="button" class="play-button" disabled={last === 0} onclick={togglePlayback}>{playing ? 'Pause' : 'Play'}</button>
        <button type="button" class="transport-button" aria-label="Next tick" title="Next tick" disabled={index === last} onclick={() => seek(index + 1)}>›</button>
      </div>
      <div class="timeline">
        <div class="timeline-caption"><span>Tick {tick}</span><span>{index + 1} / {ticks.length}</span></div>
        <input
          type="range"
          aria-label="Playback position"
          aria-valuetext={`Tick ${tick}`}
          min="0"
          max={last}
          value={index}
          disabled={last === 0}
          oninput={(event) => seek(event.currentTarget.valueAsNumber)}
        />
      </div>
      <label class="speed">
        <span>Speed</span>
        <select bind:value={speed}>
          <option value={0.5}>0.5×</option>
          <option value={1}>1×</option>
          <option value={2}>2×</option>
          <option value={4}>4×</option>
        </select>
      </label>
    </div>
    <div class="panels" class:paired={comparison !== null}>
      {#key primary}<TracePanel trace={primary} {tick} slot="primary" />{/key}
      {#if comparison}
        {#key comparison}<TracePanel trace={comparison} {tick} slot="comparison" onRemove={removeComparison} />{/key}
      {/if}
    </div>
  {:else if loadingDemo}
    <div class="empty" role="status">Loading bundled trace…</div>
  {:else}
    <div class="empty"><button type="button" class="primary-button" disabled={importing} onclick={() => primaryInput.click()}>Choose a trace file</button></div>
  {/if}
</main>
