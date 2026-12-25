// Decode parity, recovery and graph replay for each link. Included by tp_allreduce_parity.cu
// after the shared pair, reference and device buffer helpers.

void bench_decode(Pair& p, Dev d[2]) {
    for (int rows : {1, 8, 9, 32, 64}) {
        const int n = rows * N;
        for (int r = 0; r < 2; ++r) d[r].ensure(r, (size_t) n);
        cudaGraphExec_t ge[2] = {nullptr, nullptr};
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(g_dev[r]));
            std::vector<float> start(n, r ? -1.f : 1.f);
            CK(cudaMemcpyAsync(d[r].in, start.data(), n * sizeof(float), cudaMemcpyHostToDevice, p.s[r]));
            CK(cudaStreamSynchronize(p.s[r]));
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(p.s[r], cudaStreamCaptureModeThreadLocal));
            for (int k = 0; k < 100; ++k) tp_allreduce_f32(d[r].in, d[r].in, n, p.dec[r], p.s[r]);
            CK(cudaStreamEndCapture(p.s[r], &g));
            CK(cudaGraphInstantiate(&ge[r], g, 0));
            CK(cudaGraphDestroy(g));
        }
        double best = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 2; ++r) {
                CK(cudaSetDevice(g_dev[r]));
                CK(cudaGraphLaunch(ge[r], p.s[r]));
            }
            for (int r = 0; r < 2; ++r) {
                CK(cudaSetDevice(g_dev[r]));
                CK(cudaStreamSynchronize(p.s[r]));
            }
            best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100);
        }
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(g_dev[r]));
            CK(cudaGraphExecDestroy(ge[r]));
            std::vector<float> sum(n);
            CK(cudaMemcpy(sum.data(), d[r].in, n * sizeof(float), cudaMemcpyDeviceToHost));
            if (!std::all_of(sum.begin(), sum.end(), [](float v) { return v == 0.f; }))
                fail("in-place graph sum", p.name, rows, r);
        }
        if (tp_sync_timed_out(p.dec[0])) fail("decode benchmark timeout", p.name, rows, 0);
        std::printf("%s: bench decode all-reduce T=%d: %.2f us\n", p.name, rows, best);
    }
}

void check_decode(Pair& p, Dev d[2]) {
    const int before = fails;
    for (int cap : {-4, 1, 2, 3, 5}) {
        TpSync bad[2];
        std::string err;
        if (tp_sync_alloc(bad, g_dev[0], g_dev[1], cap, 0, p.link, err)) {
            tp_sync_free(bad);
            fail("accepted invalid capacity", p.name, cap, 0);
        }
    }
    // Lazy loading a delay kernel while its peer spins can synchronize the
    // entire context. Load it first, then prime both head kernels in order.
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(g_dev[r]));
        cudaFuncAttributes attr;
        CK(cudaFuncGetAttributes(&attr, spin_kernel));
    }
    check_head(p, 5, 1, false, 101);
    for (int rows : {1, 8, 9, 64, 65}) check_f32(p, d, rows, 101 + rows, 0, 20000, true);
    check_f32(p, d, 8, 181, 20000, 0, true, 4);
    if (tp_sync_timed_out(p.dec[0])) fail("unexpected timeout before head", p.name, 0, 0);
    // Force the greedy winner into each rank and slice in the concurrent T=1 case.
    for (int j = 0; j < 2 * TpSync::kHeadSub; ++j) check_head(p, 1, 1, false, 69, j);
    for (bool striped : {false, true})
        for (int keep : {0, 1, 8, 64}) check_head(p, 5, keep, striped, 100 + keep);
    if (p.link == TpLink::Host) {
        constexpr int width = 512, rows = 3;
        float* stage = nullptr;
        CK(cudaHostAlloc(&stage, rows * width * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable));
        const auto values = partial(rows * width, 37);
        CK(cudaSetDevice(g_dev[1]));
        CK(cudaMemcpy(d[1].in, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
        for (bool striped : {false, true}) {
            both([&](int r) {
                if (r) tp_push_logits_f32(d[r].in, stage, rows, width, width, p.dec[r], p.s[r]);
                else tp_wait_logits(p.dec[r], p.s[r], stage, d[r].out, rows, width, width, striped);
                CK(cudaStreamSynchronize(p.s[r]));
            });
            CK(cudaSetDevice(g_dev[0]));
            std::vector<float> got(2 * rows * width);
            CK(cudaMemcpy(got.data(), d[0].out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < rows * width; ++i) {
                const int col = i % width;
                const int id = striped ? tp_head_stripe_id(1, col) : width + col;
                if (got[2 * width * (i / width) + id] != values[i]) { fail("staged logits", p.name, striped, i); break; }
            }
        }
        CK(cudaFreeHost(stage));
    }
    for (int rows : {1, 9}) {
        CK(cudaSetDevice(g_dev[0]));
        const int n = rows * N;
        CK(cudaMemsetAsync(d[0].out, 0xa5, n * sizeof(float), p.s[0]));
        tp_sync_abort(p.dec[0]);
        tp_allreduce_f32(d[0].in, d[0].out, n, p.dec[0], p.s[0]);
        tp_wait_logits(p.dec[0], p.s[0], d[0].in, d[0].out, rows, N / 2, N / 2);
        CK(cudaStreamSynchronize(p.s[0]));
        std::vector<unsigned> out(n);
        CK(cudaMemcpy(out.data(), d[0].out, n * sizeof(float), cudaMemcpyDeviceToHost));
        if (!std::all_of(out.begin(), out.end(), [](unsigned v) { return v == 0xa5a5a5a5u; }))
            fail("aborted rank consumed inbox", p.name, rows, 0);
        std::string err;
        if (!tp_sync_recover(p.dec, 5000, err)) { fail("decode recovery", p.name, rows, 0); return; }
        check_f32(p, d, rows, 200 + rows, 0, 0, true);
    }
    std::printf("%s: in-place, distributed head, abort and reuse %s\n", p.name, before == fails ? "ok" : "FAILED");
}
