// Build with the repository lock and the very same snapshot used to grade submissions.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');

const [lockPath, specPath, mode, graphRoot] = process.argv.slice(2);
const read = path => JSON.parse(fs.readFileSync(path, 'utf8'));
const lock = read(lockPath);
const dependencies = read(specPath).policy.package_pins;
assert.deepEqual(dependencies, lock.npm_pinned_versions, 'grader pins differ from SAKAE_LOCK.json');
assert.equal(dependencies.typescript, '7.0.2', 'this grader requires typescript@7.0.2');
const exact = /^\d+\.\d+\.\d+$/;
for (const version of [...Object.values(dependencies), lock.local_toolchains.pnpm]) {
  assert.ok(exact.test(version) && version !== '0.0.0', 'invalid locked version ' + version);
}
// Walk package boundaries, including pnpm's physical peer contexts and scoped aliases.
function compilerManifests(root) {
  const visited = new Set();
  const compilers = [];
  function visitPackage(dir) {
    const manifest = path.join(dir, 'package.json');
    if (!fs.existsSync(manifest)) return;
    const actual = fs.realpathSync(manifest);
    if (visited.has(actual)) return;
    visited.add(actual);
    const pkg = read(actual);
    if (pkg.name === 'typescript' || pkg.name?.startsWith('@typescript/typescript-')) {
      assert.equal(pkg.version, dependencies.typescript, 'unexpected compiler version in ' + manifest);
      compilers.push({name:pkg.name, version:pkg.version, manifest:actual});
    }
    visitModules(path.join(path.dirname(actual), 'node_modules'));
  }
  function visitModules(dir) {
    if (!fs.existsSync(dir)) return;
    const actual = fs.realpathSync(dir);
    if (visited.has(actual)) return;
    visited.add(actual);
    for (const entry of fs.readdirSync(actual, {withFileTypes:true})) {
      if (!(entry.isDirectory() || entry.isSymbolicLink())) continue;
      const sub = path.join(actual, entry.name);
      if (entry.name === '.pnpm') {
        for (const bucket of fs.readdirSync(sub)) {
          visitModules(bucket === 'node_modules' ? path.join(sub, bucket) : path.join(sub, bucket, 'node_modules'));
        }
      } else if (entry.name.startsWith('@')) {
        for (const pkg of fs.readdirSync(sub)) visitPackage(path.join(sub, pkg));
      } else if (!entry.name.startsWith('.')) {
        visitPackage(sub);
      }
    }
  }
  visitModules(root);
  assert.ok(compilers.some(pkg => pkg.name === 'typescript'), 'TypeScript package missing from installed graph');
  return compilers.sort((a,b) => a.manifest.localeCompare(b.manifest));
}

if (mode === '--workspace') {
  process.stdout.write('overrides:\n  typescript: "' + dependencies.typescript + '"\n');
} else if (mode === '--typescript-only') {
  process.stdout.write(JSON.stringify(compilerManifests(graphRoot)) + '\n');
} else if (mode) {
  const installedModules = mode;
  const installed = {};
  for (const [name, version] of Object.entries(dependencies)) {
    const manifest = read(path.join(installedModules, name, 'package.json'));
    assert.equal(manifest.name, name, 'unexpected installed package for ' + name);
    assert.equal(manifest.version, version, 'incorrect installed version for ' + name);
    installed[name] = manifest.version;
  }
  compilerManifests(installedModules);
  process.stdout.write(JSON.stringify(installed) + '\n');
} else {
  process.stdout.write(JSON.stringify({
    name: 'sakae-grader', private: true,
    packageManager: 'pnpm@' + lock.local_toolchains.pnpm, dependencies
  }) + '\n');
}
