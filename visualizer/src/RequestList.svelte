<script lang="ts">
  import type { RequestFrame, WorkloadRequest } from './trace';

  interface Props {
    workload: WorkloadRequest[];
    byId: ReadonlyMap<string, RequestFrame>;
    colors: ReadonlyMap<string, string>;
    selected: string | null;
    measured: boolean;
    onSelect: (id: string) => void;
  }

  const stateNames = { scheduled: 'Scheduled', queued: 'Waiting', running: 'Running', finished: 'Finished' };
  let { workload, byId, colors, selected, measured, onSelect }: Props = $props();
</script>

<ul class="requests" aria-label="Workload requests">
  {#each workload as request (request.id)}
    {@const frame = byId.get(request.id)}
    {@const state = frame?.state ?? 'scheduled'}
    <li class="request" class:selected={selected === request.id} style:--request-color={colors.get(request.id)}>
      <button type="button" class="request-name" aria-pressed={selected === request.id} onclick={() => onSelect(request.id)}>
        <span class="swatch" aria-hidden="true"></span>
        <span>{request.id}</span>
        <span class="state" class:running={state === 'running'}>{stateNames[state]}</span>
      </button>
      <div class="counts">
        <span>{frame?.generatedTokens ?? 0}<span class="dim">/{request.maxNewTokens}</span> generated</span>
        <span>{frame?.cachedTokens ?? 0} cached</span>
        {#if measured && frame?.firstTokenMs != null}<span>First token {frame.firstTokenMs.toFixed(1)} ms</span>{/if}
        {#if state === 'scheduled'}<span>Arrives at tick {request.arrivalTick}</span>{/if}
      </div>
      {#if frame?.text}<div class="continuation">{frame.text}</div>{/if}
      <details>
        <summary>Prompt · {request.promptTokens} tokens</summary>
        <p>{request.prompt}</p>
      </details>
    </li>
  {/each}
</ul>

<style>
  .requests { display: grid; gap: 0.5rem; margin: 0; padding: 0; list-style: none; }

  .request {
    min-width: 0;
    padding: 0.65rem 0.75rem;
    border: 1px solid var(--line);
    border-radius: 0.45rem;
    background: var(--inset);
  }

  .request.selected { border-color: var(--request-color); }
  .request-name {
    display: flex;
    width: 100%;
    align-items: center;
    gap: 0.48rem;
    padding: 0;
    border: 0;
    color: var(--text);
    background: transparent;
    font-weight: 650;
    text-align: left;
    overflow-wrap: anywhere;
    cursor: pointer;
  }

  .request-name:hover { color: var(--request-color); }
  .swatch { flex: 0 0 0.55rem; height: 0.55rem; border-radius: 0.13rem; background: var(--request-color); }
  .state { margin-left: auto; color: var(--muted); font: 0.72rem var(--mono); }
  .state.running { color: var(--request-color); }
  .counts { display: flex; flex-wrap: wrap; gap: 0.15rem 0.8rem; margin-top: 0.3rem; color: var(--muted); font: 0.72rem/1.5 var(--mono); }
  .dim { opacity: 0.75; }
  .continuation { margin-top: 0.45rem; color: var(--text); font-size: 0.85rem; line-height: 1.5; white-space: pre-wrap; overflow-wrap: anywhere; }
  details { margin-top: 0.35rem; color: var(--muted); font-size: 0.77rem; }
  summary { width: fit-content; cursor: pointer; }
  details p { margin: 0.4rem 0 0; line-height: 1.45; white-space: pre-wrap; overflow-wrap: anywhere; }
</style>
