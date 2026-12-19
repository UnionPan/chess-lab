"use strict";
// TensorFlow.js forward pass of the jaxchess networks, for the in-browser demo. It mirrors
// jaxchess/standalone/chessnet.py, which stays the reference: jaxchess.standalone.inbrowser
// only uses a backend after its outputs agree with NumPy's on probe positions.
//
// Python calls load() and forward() synchronously with NumPy arrays (PyProxy objects), and
// forward() writes into output arrays that Python allocated.

const accelerator = (() => {
  const networks = [];
  let available = [];

  function use(backend) {
    // Every backend was initialised in start(), so this switch completes synchronously.
    tf.setBackend(backend);
    if (tf.getBackend() !== backend) throw new Error(`could not switch to ${backend}`);
  }

  async function start(candidates) {
    for (const backend of candidates) {
      try {
        if (!(await tf.setBackend(backend))) continue;
        await tf.ready();
        // One small convolution read back synchronously, as every forward pass will be. This
        // rejects backends whose synchronous reads do not work here, such as WebGPU in a worker.
        const center = tf.tidy(() => tf.conv2d(tf.ones([1, 8, 8, 4]), tf.ones([3, 3, 4, 4]), 1, "same").dataSync()[36]);
        if (center === 36) available.push(backend);
      } catch (error) {
        console.warn(`TensorFlow.js ${backend} backend unavailable:`, error);
      }
    }
    if (available.length) use(available[0]);
    return available;
  }

  function readArray(proxy, type) {
    const buffer = proxy.getBuffer(type);
    try {
      if (!buffer.c_contiguous) throw new Error("expected a C-contiguous array");
      return {data: buffer.data.slice(), shape: Array.from(buffer.shape)};
    } finally {
      buffer.release();
    }
  }

  function writeArray(proxy, values) {
    const buffer = proxy.getBuffer("f32");
    try {
      if (buffer.data.length !== values.length) throw new Error("output size mismatch");
      buffer.data.set(values);
    } finally {
      buffer.release();
    }
  }

  function load(configJson, names, arrays, convMap) {
    const config = JSON.parse(configJson);
    const weights = {};
    for (let i = 0; i < names.length; i++) {
      const array = arrays.get(i);
      try {
        const {data, shape} = readArray(array, "f32");
        weights[names.get(i)] = tf.tensor(data, shape, "float32");
      } finally {
        array.destroy();
      }
    }
    const network = {config, weights, backend: tf.getBackend(), convMap: null};
    if (convMap) network.convMap = tf.tensor1d(readArray(convMap, "i32").data, "int32");
    networks.push(network);
    return networks.length - 1;
  }

  function run(network, x) {
    const c = network.config;
    const W = name => {
      const weight = network.weights[name];
      if (!weight) throw new Error(`missing weight ${name}`);
      return weight;
    };
    const batch = x.shape[0];
    const dense = (input, name) => {
      const w = W(`${name}/w`);
      const flat = tf.reshape(input, [-1, input.shape[input.shape.length - 1]]);
      const y = tf.add(tf.matMul(flat, w), W(`${name}/b`));
      return tf.reshape(y, [...input.shape.slice(0, -1), w.shape[1]]);
    };
    const norm = (input, name) => {
      const centered = tf.sub(input, tf.mean(input, -1, true));
      const variance = tf.mean(tf.square(centered), -1, true);
      const normalised = tf.div(centered, tf.sqrt(tf.add(variance, 1e-5)));
      return tf.add(tf.mul(normalised, W(`${name}/scale`)), W(`${name}/bias`));
    };
    const conv = (input, name) => tf.conv2d(input, W(`${name}/w`), 1, "same");
    const gelu = input => {
      const cubic = tf.add(input, tf.mul(0.044715, tf.pow(input, 3)));
      return tf.mul(tf.mul(0.5, input), tf.add(1, tf.tanh(tf.mul(Math.sqrt(2 / Math.PI), cubic))));
    };

    let h;
    if (c.architecture === "resnet") {
      h = tf.relu(norm(conv(x, "stem/conv"), "stem/norm"));
      for (let block = 0; block < c.blocks; block++) {
        const p = `block${block}`;
        let y = tf.relu(norm(conv(h, `${p}/conv1`), `${p}/norm1`));
        y = norm(conv(y, `${p}/conv2`), `${p}/norm2`);
        if (c.squeeze_excitation) {
          const pooled = tf.mean(y, [1, 2]);
          const gate = dense(tf.relu(dense(pooled, `${p}/se1`)), `${p}/se2`);
          const [scale, shift] = tf.split(gate, 2, -1);
          const broadcast = t => tf.reshape(t, [batch, 1, 1, -1]);
          y = tf.add(tf.mul(y, broadcast(tf.sigmoid(scale))), broadcast(shift));
        }
        h = tf.relu(tf.add(h, y));
      }
      h = tf.reshape(h, [batch, 64, -1]);
    } else if (c.architecture === "transformer") {
      h = tf.add(dense(tf.reshape(x, [batch, 64, -1]), "stem"), W("position"));
      for (let block = 0; block < c.blocks; block++) {
        const p = `block${block}`;
        const qkv = dense(norm(h, `${p}/norm1`), `${p}/qkv`);
        const [q, k, v] = tf.split(qkv, 3, -1).map(t => tf.transpose(tf.reshape(t, [batch, 64, c.heads, -1]), [0, 2, 1, 3]));
        const logits = tf.div(tf.matMul(q, k, false, true), Math.sqrt(q.shape[3]));
        const attended = tf.reshape(tf.transpose(tf.matMul(tf.softmax(logits, -1), v), [0, 2, 1, 3]), [batch, 64, -1]);
        h = tf.add(h, dense(attended, `${p}/out`));
        h = tf.add(h, dense(gelu(dense(norm(h, `${p}/norm2`), `${p}/ff1`)), `${p}/ff2`));
      }
      h = norm(h, "final_norm");
    } else if (c.architecture === "mlp") {
      h = tf.relu(dense(tf.reshape(x, [batch, -1]), "stem"));
      for (let block = 0; block < c.blocks; block++) {
        const p = `block${block}`;
        h = tf.add(h, dense(tf.relu(norm(h, `${p}/norm`)), `${p}/dense`));
      }
      h = tf.relu(h);
    } else {
      throw new Error(`unsupported architecture ${c.architecture}`);
    }

    let policy;
    if (c.architecture === "mlp") {
      policy = dense(h, "policy");
    } else if (c.policy_head === "dense") {
      policy = dense(tf.reshape(tf.relu(dense(h, "policy/reduce")), [batch, -1]), "policy/dense");
    } else if (c.policy_head === "conv") {
      const y = tf.relu(norm(conv(tf.reshape(h, [batch, 8, 8, -1]), "policy/conv"), "policy/norm"));
      const planes = tf.reshape(conv(y, "policy/planes"), [batch, 64 * 73]);
      policy = tf.gather(tf.concat([planes, tf.zeros([batch, 1])], 1), network.convMap, 1);
    } else if (c.policy_head === "attention") {
      const embedded = tf.relu(dense(h, "policy/embed"));
      const query = dense(embedded, "policy/query");
      const key = dense(embedded, "policy/key");
      const regular = tf.reshape(tf.div(tf.matMul(query, key, false, true), Math.sqrt(query.shape[2])), [batch, 4096]);
      const rows = [];
      for (const direction of [-1, 0, 1]) {
        const targets = [0, 1, 2, 3, 4, 5, 6, 7].map(file => Math.min(63, Math.max(56, 56 + file + direction)));
        const base = tf.gather(regular, targets.map((target, file) => 64 * (48 + file) + target), 1);
        const offset = dense(tf.gather(key, targets, 1), "policy/promotion");
        rows.push(tf.add(tf.expandDims(base, 2), offset));
      }
      policy = tf.concat([regular, tf.reshape(tf.stack(rows, 2), [batch, 72])], 1);
    } else {
      throw new Error(`unsupported policy head ${c.policy_head}`);
    }

    const hidden = c.architecture === "mlp"
      ? tf.relu(dense(h, "value/hidden"))
      : tf.relu(dense(tf.reshape(tf.relu(dense(h, "value/reduce")), [batch, -1]), "value/hidden"));
    const out = dense(hidden, "value/out");
    if (c.value_head === "wdl") {
      const wdl = tf.softmax(out, -1);
      const [win, , loss] = tf.split(wdl, 3, -1);
      return [policy, tf.reshape(tf.sub(win, loss), [batch]), wdl];
    }
    return [policy, tf.tanh(tf.reshape(out, [batch])), null];
  }

  function forward(handle, features, logits, values, wdl) {
    const network = networks[handle];
    if (tf.getBackend() !== network.backend) use(network.backend);
    const input = readArray(features, "f32");
    const [policy, value, probabilities] = tf.tidy(() => {
      const outputs = run(network, tf.tensor(input.data, input.shape, "float32"));
      return outputs.map(output => output && output.dataSync());
    });
    writeArray(logits, policy);
    writeArray(values, value);
    if (probabilities) writeArray(wdl, probabilities);
  }

  return {start, use, load, forward, backends: () => available.slice()};
})();
