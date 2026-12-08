// Serving simulator for the slides. Drives the real BlockManager with a chat-like workload and
// writes CSVs to the directory given as argv[1]:
//   sim_summary.csv   one row per block size (block_size = MAX_SEQ_LEN is the reserve-max cache)
//   sim_timeline.csv  per-step running / waiting / tokens stored / slots reserved
//   sim_snapshot.csv  every running request's block table at one step (memory map figure)
//   sim_lengths.csv   the workload's prompt + output lengths
//   toy_tables.csv    a tiny hand-sized run (block-table diagram)
#include "block_manager.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <random>
#include <string>
#include <vector>

using namespace std;

const int MAX_SEQ_LEN = 2048;
const int TOTAL_SLOTS = 64 * MAX_SEQ_LEN; // KV memory: room for 64 max-length requests
const int NUM_REQUESTS = 2000;
const int SNAPSHOT_STEP = 400;

struct Request {
    int prompt_len;
    int output_len;
};

// ShareGPT-like lengths (vLLM paper: mean prompt ~161, mean output ~338), lognormal, total <= MAX_SEQ_LEN
vector<Request> make_requests(int n, mt19937 &rng) {
    auto lognormal_with_mean = [](double mean, double sigma) {
        return lognormal_distribution<double>(log(mean) - sigma * sigma / 2, sigma);
    };
    auto prompt = lognormal_with_mean(161, 1.0);
    auto output = lognormal_with_mean(338, 0.9);
    vector<Request> reqs(n);
    for (Request &r: reqs) {
        r.prompt_len = clamp((int)prompt(rng), 4, MAX_SEQ_LEN / 2);
        r.output_len = clamp((int)output(rng), 4, MAX_SEQ_LEN - r.prompt_len);
    }
    return reqs;
}

struct Running {
    int req;      // index into the workload
    int id;       // BlockManager request id
    int generated;
};

struct Summary {
    int steps = 0;
    double avg_running = 0;
    int peak_running = 0;
    double avg_used = 0;     // tokens actually stored, averaged over steps
    double avg_reserved = 0; // slots owned by running requests, averaged over steps
    int preemptions = 0;
    long tokens_generated = 0;
};

// Offline serving: every request is queued at step 0. Each step admits waiting requests (FCFS) while
// blocks remain, gives each running request one new token (preempting the newest request if the pool
// runs dry), and frees finished requests.
Summary simulate(const vector<Request> &reqs, int block_size, FILE *timeline, FILE *snapshot) {
    const int num_blocks = TOTAL_SLOTS / block_size;
    const int watermark = num_blocks / 100; // keep 1% free on admission, like vLLM
    BlockManager bm(num_blocks, block_size);

    deque<int> waiting;
    for (int i = 0; i < (int)reqs.size(); i++) waiting.push_back(i);
    vector<int> progress(reqs.size(), 0); // tokens generated before a preemption (kept, recomputed)
    vector<Running> running;
    Summary s;

    auto blocks_for = [&](int tokens) { return (tokens + block_size - 1) / block_size; };

    while (!waiting.empty() || !running.empty()) {
        // Admit: prefill the prompt (+ anything generated before a preemption)
        while (!waiting.empty()) {
            int i = waiting.front();
            int need = blocks_for(reqs[i].prompt_len + progress[i] + 1);
            if (bm.num_free_blocks() - need < watermark && !running.empty()) break;
            int id = bm.add_request();
            if (id < 0) break;
            for (int t = 0; t < reqs[i].prompt_len + progress[i]; t++) bm.append_token(id);
            running.push_back({i, id, progress[i]});
            waiting.pop_front();
        }

        // Decode one token per running request
        for (size_t k = 0; k < running.size(); k++) {
            bool alive = true;
            while (bm.append_token(running[k].id) < 0) {
                // Out of blocks: preempt the newest request (its tokens get recomputed when it returns)
                Running victim = running.back();
                running.pop_back();
                bm.free_request(victim.id);
                progress[victim.req] = victim.generated;
                waiting.push_front(victim.req);
                s.preemptions++;
                if (k == running.size()) { // the victim was this request
                    alive = false;
                    break;
                }
            }
            if (alive) running[k].generated++;
        }

        // Stats for this step
        long used = 0, reserved = 0;
        for (const Running &r: running) {
            used += bm.seq_len(r.id);
            reserved += (long)bm.block_table(r.id).size() * block_size;
        }
        s.avg_running += running.size();
        s.avg_used += used;
        s.avg_reserved += reserved;
        s.peak_running = max(s.peak_running, (int)running.size());
        s.tokens_generated += running.size();
        if (timeline) {
            fprintf(timeline, "%d,%d,%zu,%zu,%ld,%ld\n", block_size, s.steps, running.size(), waiting.size(), used,
                    reserved);
        }
        if (snapshot && s.steps == SNAPSHOT_STEP) {
            for (const Running &r: running) {
                const vector<int> &table = bm.block_table(r.id);
                int len = bm.seq_len(r.id);
                for (size_t b = 0; b < table.size(); b++) {
                    int fill = min(block_size, len - (int)b * block_size);
                    fprintf(snapshot, "%d,%d,%zu,%d,%d\n", block_size, r.req, b, table[b], fill);
                }
            }
        }

        // Free finished requests
        for (size_t k = 0; k < running.size();) {
            if (running[k].generated >= reqs[running[k].req].output_len) {
                bm.free_request(running[k].id);
                running.erase(running.begin() + (long)k);
            } else {
                k++;
            }
        }
        s.steps++;
    }

    s.avg_running /= s.steps;
    s.avg_used /= s.steps;
    s.avg_reserved /= s.steps;
    return s;
}

// Tiny run for the block-table diagram: 12 blocks of 4 tokens, three requests grow in turns,
// request B finishes, request D arrives and reuses B's freed blocks.
void toy(FILE *out) {
    BlockManager bm(12, 4);
    fprintf(out, "phase,request,logical,physical,fill\n");
    auto dump = [&](const char *phase, const vector<pair<char, int>> &live) {
        for (auto [name, id]: live) {
            const vector<int> &t = bm.block_table(id);
            int len = bm.seq_len(id);
            for (size_t b = 0; b < t.size(); b++) {
                fprintf(out, "%s,%c,%zu,%d,%d\n", phase, name, b, t[b], min(4, len - (int)b * 4));
            }
        }
    };
    int a = bm.add_request(), b = bm.add_request(), c = bm.add_request();
    int lens[3] = {7, 10, 5};
    for (int t = 0; t < 10; t++) {
        if (t < lens[0]) bm.append_token(a);
        if (t < lens[1]) bm.append_token(b);
        if (t < lens[2]) bm.append_token(c);
    }
    dump("before", {{'A', a}, {'B', b}, {'C', c}});
    bm.free_request(b);
    int d = bm.add_request();
    for (int t = 0; t < 9; t++) bm.append_token(d);
    dump("after", {{'A', a}, {'C', c}, {'D', d}});
}

int main(int argc, char **argv) {
    string dir = argc > 1 ? argv[1] : ".";
    auto open = [&](const char *name) { return fopen((dir + "/" + name).c_str(), "w"); };

    mt19937 rng(0);
    vector<Request> reqs = make_requests(NUM_REQUESTS, rng);

    FILE *lengths = open("sim_lengths.csv");
    fprintf(lengths, "prompt_len,output_len\n");
    for (const Request &r: reqs) fprintf(lengths, "%d,%d\n", r.prompt_len, r.output_len);
    fclose(lengths);

    FILE *summary = open("sim_summary.csv");
    FILE *timeline = open("sim_timeline.csv");
    FILE *snapshot = open("sim_snapshot.csv");
    fprintf(summary, "block_size,steps,avg_running,peak_running,avg_used,avg_reserved,preemptions,tokens\n");
    fprintf(timeline, "block_size,step,running,waiting,used,reserved\n");
    fprintf(snapshot, "block_size,request,logical,physical,fill\n");
    for (int bs: {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, MAX_SEQ_LEN}) {
        bool keep = bs == 16 || bs == MAX_SEQ_LEN;
        Summary s = simulate(reqs, bs, keep ? timeline : nullptr, keep ? snapshot : nullptr);
        fprintf(summary, "%d,%d,%.2f,%d,%.1f,%.1f,%d,%ld\n", bs, s.steps, s.avg_running, s.peak_running, s.avg_used,
                s.avg_reserved, s.preemptions, s.tokens_generated);
        printf("block %4d: %5d steps, %6.1f running (peak %d), %5.1f%% of reserved slots used, %d preemptions\n", bs,
               s.steps, s.avg_running, s.peak_running, 100 * s.avg_used / s.avg_reserved, s.preemptions);
    }
    fclose(summary);
    fclose(timeline);
    fclose(snapshot);

    FILE *t = open("toy_tables.csv");
    toy(t);
    fclose(t);
}
