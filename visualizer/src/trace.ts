import Ajv from 'ajv';
import traceSchema from '../../bench/workloads/trace.schema.json';
import workloadSchema from '../../bench/workloads/workload.schema.json';

export interface WorkloadRequest {
  id: string;
  prompt: string;
  promptTokens: number;
  arrivalTick: number;
  maxNewTokens: number;
}

export interface Workload {
  version: 1;
  id: string;
  title: string;
  pageSize: number;
  pageCount: number;
  reserveTokens: number;
  requests: WorkloadRequest[];
}

export interface RequestFrame {
  id: string;
  state: 'queued' | 'running' | 'finished';
  cachedTokens: number;
  generatedTokens: number;
  text: string;
  blocks: number[];
  firstTokenMs: number | null;
}

export interface Frame {
  tick: number;
  elapsedMs: number | null;
  batch: string[];
  requests: RequestFrame[];
}

export interface Trace {
  version: 1;
  workload: Workload;
  source: 'measured' | 'simulated';
  policy: 'paged' | 'reserve-max';
  status: 'completed' | 'capacity-exhausted';
  detail?: string;
  model?: string;
  frames: Frame[];
}

export interface PhysicalPage {
  owner: string;
  logicalPage: number;
  usedSlots: number;
}

const validator = new Ajv({ allErrors: false, strict: false });
validator.addSchema(workloadSchema);
const validate = validator.compile<Trace>(traceSchema);
const MAX_SLOT_COUNT = 2 ** 31 - 1;

export function parseTrace(candidate: unknown): Trace {
  if (!validate(candidate)) {
    const error = validate.errors?.[0];
    const location = error?.instancePath || 'trace';
    const unexpected = error?.params.additionalProperty;
    throw new Error(`${location} ${error?.message ?? 'is invalid'}${unexpected ? ` (${unexpected})` : ''}`);
  }

  const workload = candidate.workload;
  const capacity = workload.pageCount * workload.pageSize;
  if (capacity > MAX_SLOT_COUNT) throw new Error('Workload exceeds the CUDA slot index range');
  if (workload.reserveTokens > capacity || workload.reserveTokens % workload.pageSize !== 0) {
    throw new Error('Reserve size must be a multiple of page size and fit in the cache');
  }
  const requests = new Map(workload.requests.map((request) => [request.id, request]));
  if (requests.size !== workload.requests.length) throw new Error('Workload request IDs must be unique');

  let previousTick = -1;
  let previousElapsed = 0;
  for (const frame of candidate.frames) {
    if (frame.tick <= previousTick) throw new Error('Trace ticks must increase');
    previousTick = frame.tick;
    if (candidate.source === 'measured') {
      if (frame.elapsedMs === null || !Number.isFinite(frame.elapsedMs) || frame.elapsedMs < previousElapsed) {
        throw new Error(`Tick ${frame.tick} requires finite, nondecreasing elapsed time`);
      }
      previousElapsed = frame.elapsedMs;
    } else if (frame.elapsedMs !== null) {
      throw new Error(`Simulated tick ${frame.tick} cannot include elapsed time`);
    }

    const seenRequests = new Set<string>();
    const seenPages = new Set<number>();
    for (const request of frame.requests) {
      const spec = requests.get(request.id);
      if (!spec || spec.arrivalTick > frame.tick || seenRequests.has(request.id)) {
        throw new Error(`Tick ${frame.tick} has an unknown, premature, or duplicate request (${request.id})`);
      }
      seenRequests.add(request.id);
      const maxCached = Math.min(request.blocks.length * workload.pageSize, spec.promptTokens + request.generatedTokens);
      if (request.generatedTokens > spec.maxNewTokens || request.cachedTokens > maxCached) {
        throw new Error(`Request ${request.id} exceeds its token or page capacity`);
      }
      if (request.state !== 'running' && request.blocks.length > 0) {
        throw new Error(`Request ${request.id} owns pages while ${request.state}`);
      }
      if (request.firstTokenMs !== null && (frame.elapsedMs === null || !Number.isFinite(request.firstTokenMs) || request.firstTokenMs > frame.elapsedMs)) {
        throw new Error(`Request ${request.id} has a first-token time outside the measured frame`);
      }
      for (const page of request.blocks) {
        if (page >= workload.pageCount || seenPages.has(page)) {
          throw new Error(`Tick ${frame.tick} has an out-of-range or shared physical page (${page})`);
        }
        seenPages.add(page);
      }
    }
    if (frame.batch.some((id) => !seenRequests.has(id))) throw new Error(`Tick ${frame.tick} has an unknown batch member`);
  }
  if (candidate.status === 'completed') {
    const final = candidate.frames[candidate.frames.length - 1];
    if (final.requests.filter((request) => request.state === 'finished').length !== requests.size) {
      throw new Error('A completed trace must show every request finished in its final frame');
    }
  }
  return candidate;
}

export function sameWorkload(left: Workload, right: Workload): boolean {
  return left.id === right.id && left.pageSize * left.pageCount === right.pageSize * right.pageCount &&
    left.requests.length === right.requests.length &&
    left.requests.every((request, index) => {
      const other = right.requests[index];
      return request.id === other.id && request.prompt === other.prompt && request.promptTokens === other.promptTokens &&
        request.arrivalTick === other.arrivalTick && request.maxNewTokens === other.maxNewTokens;
    });
}

export function traceTicks(traces: readonly Trace[]): number[] {
  const ticks = new Set<number>();
  for (const trace of traces) for (const frame of trace.frames) ticks.add(frame.tick);
  return [...ticks].sort((left, right) => left - right);
}

function lastAtOrBefore<T>(items: readonly T[], tick: number, readTick: (item: T) => number): number {
  let left = 0;
  let right = items.length;
  while (left < right) {
    const middle = Math.floor((left + right) / 2);
    if (readTick(items[middle]) <= tick) left = middle + 1;
    else right = middle;
  }
  return left - 1;
}

export function frameAtTick(trace: Trace, tick: number): Frame | undefined {
  return trace.frames[lastAtOrBefore(trace.frames, tick, (frame) => frame.tick)];
}

export function cursorAtTick(ticks: readonly number[], tick: number): number {
  return Math.max(0, lastAtOrBefore(ticks, tick, (value) => value));
}

export function physicalPages(frame: Frame | undefined, pageSize: number): Map<number, PhysicalPage> {
  const pages = new Map<number, PhysicalPage>();
  for (const request of frame?.requests ?? []) {
    request.blocks.forEach((page, index) => {
      pages.set(page, {
        owner: request.id,
        logicalPage: index,
        usedSlots: Math.min(pageSize, Math.max(0, request.cachedTokens - index * pageSize)),
      });
    });
  }
  return pages;
}

export function policyName(policy: Trace['policy']): string {
  return policy === 'paged' ? 'Paged allocation' : 'Reserve max';
}
