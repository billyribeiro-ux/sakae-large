// Fixed Playwright observer. The submission only runs in the page.
import { chromium } from 'playwright-core';
import { readFileSync } from 'node:fs';

const browser = await chromium.launch({
  args: ['--enable-unsafe-swiftshader', ...(process.platform === 'darwin' ?
    ['--single-process','--no-zygote','--in-process-gpu'] : ['--use-gl=angle','--use-angle=swiftshader'])],
});
try {
  const samples = [];
  const context = await browser.newContext({viewport:{width:192,height:128},deviceScaleFactor:1});
  for (const reduced of [false, true]) {
    const page = await context.newPage();
    await page.emulateMedia({reducedMotion: reduced ? 'reduce' : 'no-preference'});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()); });
    page.on('requestfailed', req => errors.push('request failed: ' + req.url().slice(0,160)));
    await page.route(/^https?:/, route => route.abort());
    await page.setContent('<style>*{margin:0}canvas{display:block}</style><main></main>');
    const observer = await page.evaluateHandle(() => {
      const active = new Set(), buffers = new Set(), programs = new Set(), shaders = new Set();
      const other = new Set();
      const contexts = new Set(), timers = new Set();
      let contextLosses = 0;
      document.addEventListener('webglcontextlost', () => { contextLosses++; }, true);
      for (const kind of ['Timeout','Interval']) {
        const schedule = window['set'+kind].bind(window), cancelTimer = window['clear'+kind].bind(window);
        window['set'+kind] = (fn, delay, ...args) => {
          const id = schedule(() => {
            if (kind === 'Timeout') timers.delete(id);
            if (typeof fn === 'function') fn(...args);
          }, delay);
          timers.add(id);
          return id;
        };
        window['clear'+kind] = id => { timers.delete(id); cancelTimer(id); };
      }
      const request = window.requestAnimationFrame.bind(window);
      const cancel = window.cancelAnimationFrame.bind(window);
      window.requestAnimationFrame = fn => {
        const id = request(t => { active.delete(id); fn(t); });
        active.add(id);
        return id;
      };
      window.cancelAnimationFrame = id => { active.delete(id); cancel(id); };
      let draws = 0;
      const resources = [['Buffer', buffers], ['Program', programs], ['Shader', shaders],
        ...['Texture','Renderbuffer','Framebuffer','VertexArray','Query','Sampler',
          'TransformFeedback'].map(name => [name,other])];
      for (const gl of [WebGLRenderingContext.prototype, WebGL2RenderingContext.prototype]) {
        for (const [name, live] of resources) {
          const create = gl['create' + name], remove = gl['delete' + name];
          if (!create) continue;
          gl['create' + name] = function (...args) {
            const obj = create.apply(this, args);
            if (obj) live.add(obj);
            return obj;
          };
          gl['delete' + name] = function (obj) { remove.call(this, obj); live.delete(obj); };
        }
        for (const name of ['drawArrays', 'drawElements']) {
          const draw = gl[name];
          gl[name] = function (...args) { contexts.add(this); draws++; return draw.apply(this, args); };
        }
      }
      const measure = () => ({
        pending: active.size, timers: timers.size, context_losses: contextLosses,
        gl_errors: Array.from(contexts, gl => gl.getError()).filter(code => code !== 0),
        buffers: buffers.size, programs: programs.size,
        shaders: shaders.size, other_gl_objects: other.size, animations: document.getAnimations().length,
        nodes: document.querySelector('main').childElementCount, draws,
      });
      const frameRate = () => new Promise(resolve => {
        const frame = t => {
          times.push(t);
          if (times.length < 31) request(frame);
          else resolve(30000 / (times.at(-1) - times[0]));
        };
        const times = [];
        request(frame);
      });
      return {measure, frameRate};
    });
    const source = readFileSync('scene.js', 'utf8');
    // A separate blank page decodes compositor screenshots, outside the submitted scene.
    const shots = [];
    let fps = 0, live, cleanup;
    try {
      await page.addScriptTag({ content: source });
      await page.evaluate(() => { window.dispose = window.mount(document.querySelector('main')); });
      fps = await observer.evaluate(o => o.frameRate());
      for (let i = 0; i < 4; i++) {
        shots.push((await page.screenshot()).toString('base64'));
        await page.waitForTimeout(87);
      }
      live = await observer.evaluate(o => o.measure());
      await page.evaluate(() => window.dispose());
      await page.waitForTimeout(90);
      cleanup = await observer.evaluate(o => o.measure());
    } catch (error) {
      errors.push(String(error));
    }
    const decoder = await context.newPage();
    const changed = await decoder.evaluate(async shots => {
      const pixels = [];
      for (const shot of shots) {
        const img = new Image();
        img.src = 'data:image/png;base64,' + shot;
        await img.decode();
        const canvas = document.createElement('canvas');
        canvas.width = img.width; canvas.height = img.height;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(img, 0, 0);
        pixels.push(ctx.getImageData(0, 0, img.width, img.height).data);
      }
      return pixels.slice(1).map((b, index) => {
        let count = 0;
        for (let i = 0; i < b.length; i += 4) {
          if ([0,1,2].some(c => Math.abs(b[i+c] - pixels[index][i+c]) > 8)) count++;
        }
        return count / (b.length / 4);
      });
    }, shots);
    samples.push({reduced, errors, fps, changed, live, cleanup});
    await decoder.close();
    await page.close();
  }
  console.log(JSON.stringify({browser: browser.version(), samples}));
} finally {
  await browser.close();
}
