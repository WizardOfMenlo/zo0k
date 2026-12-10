import { readFileSync } from 'node:fs';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';

const USAGE = 'usage: node wasm/run.mjs [--dir HOST::GUEST]... [--env NAME=VALUE]... MODULE.wasm [ARGUMENT]...';
const [EXIT_USAGE, EXIT_TRAP, ERRNO_AGAIN] = [2, 134, 6];
const THREAD_ID_MAX = 0x1fffffff;
const WORKER_STACK_MB = 64;
const OPTIONS_MAX = 64;
const LEB_BYTES_MAX = 5;
const SECTIONS_MAX = 4096;
const IMPORTS_MAX = 65536;
const [SECTION_IMPORT, IMPORT_FUNCTION, IMPORT_MEMORY, IMPORT_GLOBAL, LIMITS_SHARED] = [2, 0, 2, 3, 3];

const emitWarning = process.emitWarning;
process.emitWarning = (warning, ...rest) => {
  const type = typeof rest[0] === 'string' ? rest[0] : rest[0]?.type;
  if (type !== 'ExperimentalWarning') emitWarning.call(process, warning, ...rest);
};
const { WASI } = await import('node:wasi');

function fail(message) {
  process.stderr.write(`run.mjs: ${message}\n`);
  process.exit(EXIT_USAGE);
}

function parseArguments(argv) {
  const options = { preopens: {}, env: {} };
  let index = 0;
  for (; index + 1 < argv.length && index < 2 * OPTIONS_MAX; index += 2) {
    const [name, value] = [argv[index], argv[index + 1]];
    if (name !== '--dir' && name !== '--env') break;
    const split = value.indexOf(name === '--dir' ? '::' : '=');
    if (split < 1) fail(`${name} takes ${name === '--dir' ? 'HOST::GUEST' : 'NAME=VALUE'}, not ${value}`);
    if (name === '--dir') options.preopens[value.slice(split + 2)] = value.slice(0, split);
    else options.env[value.slice(0, split)] = value.slice(split + 1);
  }
  if (index >= argv.length || argv[index].startsWith('--')) fail(USAGE);
  options.modulePath = argv[index];
  options.args = argv.slice(index);
  return options;
}

function readLeb(bytes, start) {
  let value = 0;
  for (let count = 0; count < LEB_BYTES_MAX; count += 1) {
    const byte = bytes[start + count];
    value += (byte & 0x7f) * 2 ** (7 * count);
    if (byte < 0x80) return [value, start + count + 1];
  }
  throw new Error('a LEB128 number of the module is too long');
}

function importedMemory(bytes) {
  let position = 8;
  for (let section = 0; section < SECTIONS_MAX && position < bytes.length; section += 1) {
    const [size, payload] = readLeb(bytes, position + 1);
    if (bytes[position] !== SECTION_IMPORT) {
      position = payload + size;
      continue;
    }
    let [count, cursor] = readLeb(bytes, payload);
    for (let entry = 0; entry < Math.min(count, IMPORTS_MAX); entry += 1) {
      for (let name = 0; name < 2; name += 1) {
        const [length, next] = readLeb(bytes, cursor);
        cursor = next + length;
      }
      const kind = bytes[cursor];
      if (kind === IMPORT_MEMORY && bytes[cursor + 1] === LIMITS_SHARED) {
        const [initial, next] = readLeb(bytes, cursor + 2);
        return new WebAssembly.Memory({ initial, maximum: readLeb(bytes, next)[0], shared: true });
      }
      if (kind !== IMPORT_FUNCTION && kind !== IMPORT_GLOBAL) break;
      cursor = kind === IMPORT_GLOBAL ? cursor + 3 : readLeb(bytes, cursor + 1)[1];
    }
    break;
  }
  return fail('a module that imports wasi.thread-spawn must import a shared memory with a maximum');
}

function wasiFor({ args, env, preopens }) {
  return new WASI({ version: 'preview1', args, env, preopens, returnOnExit: true });
}

function runThread({ module, memory, control, tid, startArg, options }) {
  const counters = new Int32Array(control);
  const wasi = wasiFor(options);
  const imports = wasi.getImportObject();
  imports.wasi_snapshot_preview1.proc_exit = (code) => {
    parentPort.postMessage({ exit: code });
    Atomics.wait(counters, 1, 0);
  };
  imports.env = { ...imports.env, memory };
  imports.wasi = {
    'thread-spawn': (argument) => {
      const spawned = Atomics.add(counters, 0, 1) + 1;
      if (spawned > THREAD_ID_MAX) return -ERRNO_AGAIN;
      parentPort.postMessage({ spawn: spawned, startArg: argument });
      return spawned;
    },
  };
  const instance = new WebAssembly.Instance(module, imports);
  wasi.finalizeBindings(instance, { memory });
  if (tid !== 0) return instance.exports.wasi_thread_start(tid, startArg);
  instance.exports._start();
  parentPort.postMessage({ exit: 0 });
  return Atomics.wait(counters, 1, 0);
}

function runThreads(module, memory, options) {
  const control = new SharedArrayBuffer(8);
  const spawn = (tid, startArg) => {
    const worker = new Worker(new URL(import.meta.url), {
      workerData: { module, memory, control, tid, startArg, options },
      resourceLimits: { stackSizeMb: WORKER_STACK_MB },
    });
    worker.on('message', (message) => {
      if ('spawn' in message) spawn(message.spawn, message.startArg);
      else process.exit(message.exit);
    });
    worker.on('error', (error) => {
      process.stderr.write(`run.mjs: thread ${tid}: ${error?.stack ?? error}\n`);
      process.exit(EXIT_TRAP);
    });
  };
  spawn(0, 0);
}

function main() {
  const options = parseArguments(process.argv.slice(2));
  if (typeof WASI.prototype.finalizeBindings !== 'function') fail('node 24.4 or newer is needed');
  const bytes = readFileSync(options.modulePath);
  const module = new WebAssembly.Module(bytes);
  const imports = WebAssembly.Module.imports(module);
  if (imports.some((entry) => entry.module === 'wasi' && entry.name === 'thread-spawn')) {
    runThreads(module, importedMemory(bytes), options);
    return;
  }
  const wasi = wasiFor(options);
  let code = EXIT_TRAP;
  try {
    code = wasi.start(new WebAssembly.Instance(module, wasi.getImportObject()));
  } catch (error) {
    process.stderr.write(`run.mjs: ${error?.stack ?? error}\n`);
  }
  process.exit(code);
}

if (isMainThread) main();
else runThread(workerData);
