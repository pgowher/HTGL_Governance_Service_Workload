'use strict';
// Caliper workload: one governance record per transaction, drawn from the calibrated class mix
// with measured record sizes. Logs per-transaction submit-to-commit latency for p99/p99.9.

const { WorkloadModuleBase } = require('@hyperledger/caliper-core');
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');

class RecordEventWorkload extends WorkloadModuleBase {
    async initializeWorkloadModule(workerIndex, totalWorkers, roundIndex, roundArguments, sutAdapter, sutContext) {
        await super.initializeWorkloadModule(workerIndex, totalWorkers, roundIndex, roundArguments, sutAdapter, sutContext);
        this.counter = 0;
        this.lines = [];
        this.classes = roundArguments.classes;
        this.cum = [];
        let s = 0;
        for (const p of roundArguments.probs) { s += p; this.cum.push(s); }
        // base64 of n random bytes: on-ledger size grows by 4/3; the record size (raw bytes) matches B1/B2.
        this.payloads = roundArguments.sizes.map((n) => crypto.randomBytes(n).toString('base64'));
        this.outDir = roundArguments.outDir;
        this.label = roundArguments.label;
    }

    pickClass() {
        const r = Math.random();
        for (let i = 0; i < this.cum.length; i++) { if (r <= this.cum[i]) { return i; } }
        return this.cum.length - 1;
    }

    async submitTransaction() {
        const c = this.pickClass();
        const id = `${this.label}-w${this.workerIndex}-${this.counter++}`;
        const request = {
            contractId: 'governance',
            contractFunction: 'RecordEvent',
            invokerIdentity: 'User1',
            contractArguments: [id, this.classes[c], this.payloads[c]],
            readOnly: false,
        };
        const t0 = process.hrtime.bigint();
        let ok = true;
        try {
            const res = await this.sutAdapter.sendRequests(request);
            if (res && typeof res.GetStatus === 'function') { ok = res.GetStatus() === 'success'; }
        } catch (err) {
            ok = false;
        }
        const t1 = process.hrtime.bigint();
        this.lines.push(`${Date.now()},${Number(t1 - t0) / 1e9},${ok ? 1 : 0}`);
    }

    async cleanupWorkloadModule() {
        fs.mkdirSync(this.outDir, { recursive: true });
        fs.writeFileSync(path.join(this.outDir, `${this.label}_w${this.workerIndex}.csv`),
            'end_ms,latency_s,ok\n' + this.lines.join('\n') + '\n');
    }
}

function createWorkloadModule() {
    return new RecordEventWorkload();
}

module.exports.createWorkloadModule = createWorkloadModule;
