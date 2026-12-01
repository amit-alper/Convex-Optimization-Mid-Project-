const assert = require("node:assert/strict");
const {readFileSync, readdirSync} = require("node:fs");
const {join} = require("node:path");
const test = require("node:test");
const {runInNewContext} = require("node:vm");

const template = readFileSync(join(__dirname, "../visualization/trajectory_viewer.html"), "utf8");

class Canvas {
    clearRect() { this.dots = []; this.strokes = []; }
    beginPath() { this.segments = []; }
    arc(x, y, radius) { this.dots.push({x, y, radius}); }
    lineTo(x, y) { this.segments.push({x, y}); }
    stroke() { this.strokes.push({color: this.strokeStyle, segments: this.segments}); }
    moveTo() {}
    setTransform() {}
    fillRect() {}
    closePath() {}
    fill() {}
    fillText() {}
    setLineDash() {}
}

class Element extends EventTarget {
    constructor(tag) {
        super();
        this.tagName = tag.toUpperCase();
        this.children = [];
        this.options = [];
        this.value = "";
        this.style = {};
        this.clientWidth = 500;
        this.clientHeight = 300;
        this.canvas = new Canvas();
    }

    append(...children) { this.children.push(...children); }
    add(option) {
        if (!this.options.length) this.value = option.value;
        this.options.push(option);
    }
    replaceChildren(...options) {
        this.options = [];
        for (const option of options) this.add(option);
    }
    setAttribute() {}
    getContext() { return this.canvas; }
}

function mount(html, data) {
    const elements = new Map(Array.from(html.matchAll(/<([a-z]+)\b[^>]*\bid="([\w-]+)"[^>]*>/g),
        ([tag, name, id]) => [id, Object.assign(new Element(name), {hidden: /\shidden\b/.test(tag)})]));
    const get = id => elements.get(id);
    get("viewer-data").textContent = data;
    const document = Object.assign(new EventTarget(), {
        getElementById: get, createElement: tag => new Element(tag),
    });
    const window = Object.assign(new EventTarget(), {devicePixelRatio: 1});
    get("speed").value = "1";
    let animation;
    runInNewContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], {
        document, window,
        getComputedStyle: () => ({getPropertyValue: name => name}),
        Option: class { constructor(text, value) { this.text = text; this.value = String(value); } },
        matchMedia: () => new EventTarget(), performance: {now: () => 0},
        requestAnimationFrame: callback => { animation = callback; return 1; },
        cancelAnimationFrame: () => { animation = undefined; },
    });
    return {
        get,
        tick: time => animation(time),
        scrub(time) {
            get("scrub").value = String(time);
            get("scrub").dispatchEvent(new Event("input"));
        },
    };
}

function fixture() {
    function frame(time, attempt, stage, dimension) {
        return {time, stage, attempt, dimension, score: 1 - time / 20,
            sensors: [dimension === 3 ? [.4, .5, .03] : [.4, .5]]};
    }
    const planar = [frame(0, 0, "init", 2), frame(8, 0, "Returned solution", 2)];
    const lifting = [
        frame(1, 1, "Curvature analysis", 2),
        frame(2, 1, "Bounded 3D lift", 3),
        frame(2.5, 1, "Bounded 3D lift", 3),
        frame(3, 1, "Planar recovery candidate", 2),
        frame(4, 2, "Curvature analysis", 2),
        frame(5, 2, "Bounded 3D lift", 3),
        frame(5.5, 2, "Bounded 3D lift", 3),
        frame(6, 2, "Planar recovery candidate", 2),
        frame(7, 2, "Retained planar point", 2),
    ];
    return mount(template, JSON.stringify({instance: "test.npz", anchors: [[0, 0]], baselines: [],
        runs: [{label: "Combined", planar, lifting}]}));
}

function expectLiftMarker(get, index, expectedPoints) {
    const chart = get("lift-chart").canvas;
    const historical = chart.dots.filter(dot => dot.radius === 2.1);
    const highlights = chart.dots.filter(dot => dot.radius === 4);
    assert.equal(historical.length, expectedPoints);
    assert.equal(highlights.length, index === null ? 0 : 1);
    if (index !== null) assert.deepEqual(highlights[0], {...historical[index], radius: 4});
    assert.ok(chart.strokes.some(stroke => stroke.color === "--three" && stroke.segments.length),
        "historical curve is drawn");
    assert.ok(get("planar-chart").canvas.dots.some(dot => dot.radius === 4),
        "planar chart still highlights its current sample");
}

test("the lifted chart follows playback through planar stages and both lifting attempts", () => {
    const {get, tick} = fixture();
    expectLiftMarker(get, null, 4);
    get("play").dispatchEvent(new Event("click"));
    for (const [time, marker, stage] of [
        [1000, null, /Attempt 1.*Curvature/],
        [2200, 0, /Attempt 1.*Bounded 3D/],
        [3100, null, /Attempt 1.*Planar recovery/],
        [4200, null, /Attempt 2.*Curvature/],
        [5570, 3, /Attempt 2.*Bounded 3D/],
        [6300, null, /Attempt 2.*Planar recovery/],
        [8000, null, /Attempt 2.*Retained planar/],
    ]) {
        tick(time);
        assert.match(get("lift-status").textContent, stage);
        expectLiftMarker(get, marker, 4);
    }
});

test("the same stage can be chosen again after scrubbing", () => {
    const {get, scrub} = fixture();
    const select = get("lift-stage");
    function choose(value) {
        assert.ok(select.options.some(option => option.value === value));
        // A browser fires change only when the selected option changes.
        if (select.value === value) return;
        select.value = value;
        select.dispatchEvent(new Event("change"));
    }
    for (const [stage, marker] of [["2", 0], ["5", 2]]) {
        choose(stage);
        expectLiftMarker(get, marker, 4);
        scrub(6.2);
        choose(stage);
        assert.equal(Number(get("scrub").value), Number(stage));
        expectLiftMarker(get, marker, 4);
    }
});

if (process.env.TRAJECTORY_VIEWERS_DIR) {
    const directory = process.env.TRAJECTORY_VIEWERS_DIR;
    const files = readdirSync(directory).filter(name => name.endsWith(".html"));
    assert.equal(files.length, 12);
    for (const name of files) {
        test(`offline playback of ${name}`, () => {
            const html = readFileSync(join(directory, name), "utf8");
            assert.doesNotMatch(html, /<(?:script|link|img)\b[^>]*\b(?:src|href)=/);
            const data = html.match(/id="viewer-data">(.*?)<\/script>/)[1];
            const {get, scrub} = mount(html, data);
            const runs = JSON.parse(data).runs;
            const liftRun = get("lift-run");
            assert.equal(get("position-grid").children.length, runs.length);
            for (const option of liftRun.options) {
                liftRun.value = option.value;
                liftRun.dispatchEvent(new Event("change"));
                const frames = runs[Number(option.value)].lifting;
                const lifted = frames.filter(frame => frame.dimension === 3);
                for (const frame of frames.filter((f, i) => f.stage !== frames[i - 1]?.stage)) {
                    scrub(frame.time);
                    const displayed = frames.findLast(item => item.time <= frame.time);
                    expectLiftMarker(get, displayed.dimension === 3 ? lifted.indexOf(displayed) : null, lifted.length);
                }
            }
        });
    }
}
