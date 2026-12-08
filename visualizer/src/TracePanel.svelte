<script lang="ts">
  import PageGrid from './PageGrid.svelte';
  import RequestList from './RequestList.svelte';
  import { requestColor } from './palette';
  import { frameAtTick, physicalPages, policyName } from './trace';
  import type { Trace } from './trace';

  interface Props {
    trace: Trace;
    tick: number;
    slot: 'primary' | 'comparison';
    onRemove?: () => void;
  }

  let { trace, tick, slot, onRemove }: Props = $props();
  let selectedRequest = $state<string | null>(null);
  let selectedPage = $state<number | null>(null);
  let focusPage = $state<number | null>(null);
  let frame = $derived(frameAtTick(trace, tick));
  let records = $derived(new Map(frame?.requests.map((request) => [request.id, request])));
  let pages = $derived(physicalPages(frame, trace.workload.pageSize));
  let colors = $derived(new Map(trace.workload.requests.map((request, index) => [request.id, requestColor(index)])));
  let pageDetails = $derived(selectedPage === null ? undefined : pages.get(selectedPage));
  let capacity = $derived(trace.workload.pageCount * trace.workload.pageSize);
  let used = $derived((frame?.requests ?? []).reduce((total, request) => total + request.cachedTokens, 0));
  let assigned = $derived(pages.size * trace.workload.pageSize);
  let totalGenerated = $derived((frame?.requests ?? []).reduce((total, request) => total + request.generatedTokens, 0));

  function selectRequest(id: string) {
    selectedRequest = selectedRequest === id ? null : id;
    focusPage = selectedRequest === null ? null : records.get(selectedRequest)?.blocks[0] ?? null;
  }
</script>

<section class="panel" aria-label={`${slot === 'primary' ? 'Primary' : 'Comparison'} trace`}>
  <header class="panel-header">
    <div class="trace-title">
      <h2>{policyName(trace.policy)}</h2>
      {#if trace.model}<div class="model">{trace.model}</div>{/if}
    </div>
    <span class="source" class:measured={trace.source === 'measured'}>{trace.source === 'measured' ? 'Measured GPU' : 'Simulated'}</span>
    {#if onRemove}<button type="button" class="quiet-button remove" onclick={onRemove} aria-label="Remove comparison" title="Remove comparison">×</button>{/if}
  </header>

  {#if trace.status === 'capacity-exhausted'}
    <p class="warning">{trace.detail ?? 'This run exhausted its cache capacity.'}</p>
  {/if}

  <div class="panel-section">
    <dl class="metrics">
      <div><dt>Decode batch</dt><dd>{frame?.batch.length ?? 0}</dd></div>
      <div><dt>Pages assigned</dt><dd>{pages.size}<span>/{trace.workload.pageCount}</span></dd></div>
      <div><dt>Tokens generated</dt><dd>{totalGenerated}</dd></div>
      {#if trace.source === 'measured' && frame?.elapsedMs != null}
        <div><dt>Elapsed</dt><dd>{frame.elapsedMs.toFixed(1)} <span>ms</span></dd></div>
      {/if}
    </dl>
  </div>

  <div class="panel-section allocation">
    <div class="section-heading">
      <h3>Physical pages</h3>
      <span>{trace.workload.pageSize} token slots per page</span>
    </div>
    <PageGrid
      pageCount={trace.workload.pageCount}
      pageSize={trace.workload.pageSize}
      {pages}
      {colors}
      {selectedPage}
      {selectedRequest}
      {focusPage}
      onSelectPage={(id) => { selectedPage = selectedPage === id ? null : id; }}
    />
    <div class="capacity-track" aria-hidden="true">
      <span class="used" style:width={`${100 * used / capacity}%`}></span>
      <span class="reserved" style:width={`${100 * (assigned - used) / capacity}%`}></span>
    </div>
    <ul class="legend" aria-label="Token slot occupancy">
      <li><i class="used" aria-hidden="true"></i><strong>{used}</strong> used slots</li>
      <li><i class="reserved" aria-hidden="true"></i><strong>{assigned - used}</strong> reserved empty</li>
      <li><i class="free" aria-hidden="true"></i><strong>{capacity - assigned}</strong> free</li>
    </ul>
    {#if selectedPage !== null}
      <div class="page-inspector">
        <span>Page {selectedPage}</span>
        {#if pageDetails}
          <span>{pageDetails.owner} · logical page {pageDetails.logicalPage} · {pageDetails.usedSlots}/{trace.workload.pageSize} slots used</span>
        {:else}
          <span>Free</span>
        {/if}
      </div>
    {/if}
  </div>

  <div class="panel-section request-section">
    <div class="section-heading">
      <h3>Requests</h3>
      {#if frame?.batch.length}<span title="Requests decoded on this tick">Batch {frame.batch.join(', ')}</span>{/if}
    </div>
    <RequestList
      workload={trace.workload.requests}
      byId={records}
      {colors}
      selected={selectedRequest}
      measured={trace.source === 'measured'}
      onSelect={selectRequest}
    />
  </div>
</section>

<style>
  .panel {
    min-width: 0;
    align-self: start;
    overflow: hidden;
    border: 1px solid var(--line);
    border-radius: 0.7rem;
    background: var(--panel);
  }

  .panel-header {
    display: flex;
    flex-wrap: wrap;
    align-items: start;
    gap: 0.65rem;
    padding: 1rem 1.15rem;
  }

  .trace-title { flex: 1 1 auto; min-width: 0; }
  h2 { margin: 0; font-size: 1.16rem; font-weight: 670; letter-spacing: -0.025em; }
  .model { margin-top: 0.2rem; color: var(--muted); font: 0.72rem var(--mono); overflow-wrap: anywhere; }
  .source {
    margin-top: 0.08rem;
    padding: 0.22rem 0.45rem;
    border: 1px solid var(--line);
    border-radius: 0.3rem;
    color: var(--muted);
    font: 0.72rem var(--mono);
  }
  .source.measured { color: var(--accent); border-color: color-mix(in srgb, var(--accent) 30%, var(--line)); }
  .remove { padding: 0.1rem 0.45rem; font-size: 1rem; line-height: 1.15; }
  .warning { margin: 0 1.15rem 1rem; color: var(--warning); overflow-wrap: anywhere; }
  .panel-section { padding: 0.9rem 1.15rem; border-top: 1px solid var(--line); }

  .metrics { display: flex; flex-wrap: wrap; gap: 0.8rem 1.5rem; margin: 0; }
  .metrics dt { color: var(--muted); font-size: 0.72rem; }
  .metrics dd { margin: 0.25rem 0 0; color: var(--text); font: 1.2rem var(--mono); }
  .metrics dd span { color: var(--muted); font-size: 0.76rem; }
  .section-heading { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 0.25rem 0.6rem; margin-bottom: 0.7rem; }
  h3 { margin: 0; color: var(--text); font-size: 0.89rem; font-weight: 650; }
  .section-heading span { color: var(--muted); font: 0.72rem var(--mono); overflow-wrap: anywhere; }

  .capacity-track { display: flex; height: 0.34rem; margin-top: 0.85rem; overflow: hidden; border-radius: 0.2rem; background: var(--inset); }
  .used { background: var(--accent); }
  .reserved { background: repeating-linear-gradient(130deg, #697b90 0 2px, #263142 2px 4px); }
  .free { border: 1px solid var(--line); background: var(--inset); }
  .legend { display: flex; flex-wrap: wrap; gap: 0.3rem 0.8rem; margin: 0.6rem 0 0; padding: 0; color: var(--muted); font: 0.72rem var(--mono); list-style: none; }
  .legend strong { color: var(--text); font-weight: inherit; }
  .legend i { display: inline-block; width: 0.55rem; height: 0.55rem; margin-right: 0.24rem; border-radius: 0.12rem; }
  .page-inspector {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem 0.7rem;
    margin-top: 0.65rem;
    padding: 0.5rem 0.6rem;
    border: 1px solid var(--line);
    border-radius: 0.35rem;
    background: var(--inset);
    font: 0.72rem var(--mono);
    overflow-wrap: anywhere;
  }
  .page-inspector span + span { color: var(--muted); }

  @media (max-width: 29rem) {
    .panel-section, .panel-header { padding-inline: 0.75rem; }
    .metrics { column-gap: 1rem; }
  }
</style>
