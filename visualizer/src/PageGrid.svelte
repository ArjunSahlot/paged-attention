<script lang="ts">
  import type { PhysicalPage } from './trace';

  interface Props {
    pageCount: number;
    pageSize: number;
    pages: ReadonlyMap<number, PhysicalPage>;
    colors: ReadonlyMap<string, string>;
    selectedPage: number | null;
    selectedRequest: string | null;
    focusPage: number | null;
    onSelectPage: (id: number) => void;
  }

  const WINDOW_SIZE = 64;
  let { pageCount, pageSize, pages, colors, selectedPage, selectedRequest, focusPage, onSelectPage }: Props = $props();
  let windowIndex = $state(0);
  let lastWindow = $derived(Math.floor((pageCount - 1) / WINDOW_SIZE));
  let currentWindow = $derived(Math.min(windowIndex, lastWindow));
  let first = $derived(currentWindow * WINDOW_SIZE);
  let last = $derived(Math.min(first + WINDOW_SIZE, pageCount));
  let visiblePages = $derived(Array.from({ length: last - first }, (_, offset) => first + offset));

  $effect(() => {
    if (focusPage !== null) windowIndex = Math.floor(focusPage / WINDOW_SIZE);
  });

  function description(id: number, page: PhysicalPage | undefined): string {
    return page ? `Page ${id}, request ${page.owner}, ${page.usedSlots} of ${pageSize} slots used` : `Page ${id}, free`;
  }
</script>

<div class="page-grid" role="group" aria-label="Physical cache pages">
  {#each visiblePages as id (id)}
    {@const page = pages.get(id)}
    <button
      type="button"
      class="page"
      class:allocated={page !== undefined}
      class:highlighted={selectedRequest !== null && page?.owner === selectedRequest}
      class:muted={selectedRequest !== null && page?.owner !== selectedRequest}
      aria-label={description(id, page)}
      aria-pressed={id === selectedPage}
      title={description(id, page)}
      style:--page-color={page ? colors.get(page.owner) : undefined}
      style:--occupied={(page?.usedSlots ?? 0) / pageSize}
      onclick={() => onSelectPage(id)}
    >
      <span>{String(id).padStart(2, '0')}</span>
      {#if page}<i aria-hidden="true"></i>{/if}
    </button>
  {/each}
</div>
{#if lastWindow > 0}
  <div class="page-navigation">
    <button class="quiet-button" disabled={currentWindow === 0} onclick={() => { windowIndex = currentWindow - 1; }}>Previous</button>
    <span>Pages {first}–{last - 1} of {pageCount}</span>
    <button class="quiet-button" disabled={currentWindow === lastWindow} onclick={() => { windowIndex = currentWindow + 1; }}>Next</button>
  </div>
{/if}

<style>
  .page-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(2.9rem, 1fr));
    gap: 0.4rem;
  }

  .page {
    position: relative;
    min-width: 0;
    min-height: 2.75rem;
    padding: 0.45rem 0.35rem 0.85rem;
    border: 1px solid var(--line);
    border-radius: 0.35rem;
    color: var(--muted);
    background: var(--inset);
    font: 0.78rem var(--mono);
    cursor: pointer;
    transition: border-color 120ms, background 120ms, opacity 120ms;
  }

  .page.allocated {
    color: var(--page-color);
    border-color: color-mix(in srgb, var(--page-color) 29%, var(--line));
    background: color-mix(in srgb, var(--page-color) 9%, var(--inset));
  }

  .page.muted { opacity: 0.55; }
  .page.highlighted { border-color: var(--page-color); }
  .page:hover, .page:focus-visible, .page[aria-pressed='true'] {
    border-color: var(--text);
    opacity: 1;
  }

  .page i {
    position: absolute;
    right: 0.33rem;
    bottom: 0.38rem;
    left: 0.33rem;
    display: block;
    height: 0.25rem;
    overflow: hidden;
    border-radius: 0.15rem;
    background: repeating-linear-gradient(130deg, var(--line) 0 2px, transparent 2px 4px);
  }

  .page i::after {
    display: block;
    width: calc(var(--occupied) * 100%);
    height: 100%;
    background: var(--page-color);
    content: '';
  }

  .page-navigation {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-top: 0.65rem;
    color: var(--muted);
    font: 0.74rem var(--mono);
  }
</style>
