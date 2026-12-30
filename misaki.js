// node_modules/misaki-js/src/bart.js
var BOS = 1;
var EOS = 2;
function createBart(manifest, data, { maxLength } = {}) {
  const { config } = manifest;
  const t = (name) => {
    const x = manifest.tensors[name];
    if (!x) throw new Error(`bart: no tensor ${name}`);
    return data.subarray(x.offset, x.offset + x.shape.reduce((a, b) => a * b, 1));
  };
  const D = config.d_model;
  const eps = 1e-5;
  const graphemeToToken = /* @__PURE__ */ new Map();
  [...config.grapheme_chars].forEach((g, i) => graphemeToToken.set(g, i));
  const phonemeChars = [...config.phoneme_chars];
  const shared = t("model.shared.weight");
  const logitsBias = manifest.tensors.final_logits_bias ? t("final_logits_bias") : null;
  const vocab = shared.length / D;
  const positions = t("model.decoder.embed_positions.weight").length / D - 2;
  const limit = Math.min(maxLength ?? positions, positions);
  function linear(x, n, W, b, inDim, outDim) {
    const y = new Float32Array(n * outDim);
    for (let i = 0; i < n; i++) {
      const xo = i * inDim;
      for (let o = 0; o < outDim; o++) {
        const wo = o * inDim;
        let s = b ? b[o] : 0;
        for (let k = 0; k < inDim; k++) s += x[xo + k] * W[wo + k];
        y[i * outDim + o] = s;
      }
    }
    return y;
  }
  function layerNorm(x, n, prefix) {
    const g = t(`${prefix}.weight`);
    const b = t(`${prefix}.bias`);
    const y = new Float32Array(x.length);
    for (let i = 0; i < n; i++) {
      let mean = 0;
      for (let k = 0; k < D; k++) mean += x[i * D + k];
      mean /= D;
      let v = 0;
      for (let k = 0; k < D; k++) v += (x[i * D + k] - mean) ** 2;
      const inv = 1 / Math.sqrt(v / D + eps);
      for (let k = 0; k < D; k++) y[i * D + k] = (x[i * D + k] - mean) * inv * g[k] + b[k];
    }
    return y;
  }
  function erf(x) {
    const ax = Math.abs(x);
    if (ax > 6) return Math.sign(x);
    let r;
    if (ax < 2.5) {
      let term = ax;
      let sum = ax;
      for (let n = 1; n < 100; n++) {
        term *= -ax * ax / n;
        const a = term / (2 * n + 1);
        sum += a;
        if (Math.abs(a) < 1e-17) break;
      }
      r = 2 / Math.sqrt(Math.PI) * sum;
    } else {
      let f = 0;
      for (let n = 60; n >= 1; n--) f = n / 2 / (ax + f);
      r = 1 - Math.exp(-ax * ax) / Math.sqrt(Math.PI) / (ax + f);
    }
    return x < 0 ? -r : r;
  }
  const gelu = (v) => 0.5 * v * (1 + erf(v / Math.SQRT2));
  const add = (a, b) => a.map((x, i) => x + b[i]);
  const proj = (p, name, x, n) => linear(x, n, t(`${p}.${name}.weight`), t(`${p}.${name}.bias`), D, D);
  function attend(p, heads, q, nq, k, v, nkv, causalOffset = null) {
    const hd = D / heads;
    const scale = hd ** -0.5;
    const out = new Float32Array(nq * D);
    const w = new Float64Array(nkv);
    for (let h = 0; h < heads; h++) {
      for (let i = 0; i < nq; i++) {
        const last = causalOffset == null ? nkv - 1 : causalOffset + i;
        let max = -Infinity;
        for (let j = 0; j <= last; j++) {
          let s = 0;
          for (let c = 0; c < hd; c++) s += q[i * D + h * hd + c] * scale * k[j * D + h * hd + c];
          w[j] = s;
          if (s > max) max = s;
        }
        let sum = 0;
        for (let j = 0; j <= last; j++) sum += w[j] = Math.exp(w[j] - max);
        for (let c = 0; c < hd; c++) {
          let s = 0;
          for (let j = 0; j <= last; j++) s += w[j] * v[j * D + h * hd + c];
          out[i * D + h * hd + c] = s / sum;
        }
      }
    }
    return proj(p, "out_proj", out, nq);
  }
  function ffn(p, x, n, ffDim) {
    const h = linear(x, n, t(`${p}.fc1.weight`), t(`${p}.fc1.bias`), D, ffDim).map(gelu);
    return linear(h, n, t(`${p}.fc2.weight`), t(`${p}.fc2.bias`), ffDim, D);
  }
  function embed(ids, part, offset = 0) {
    const pos = t(`model.${part}.embed_positions.weight`);
    const x = new Float32Array(ids.length * D);
    ids.forEach((id, i) => {
      for (let k = 0; k < D; k++) x[i * D + k] = shared[id * D + k] + pos[(offset + i + 2) * D + k];
    });
    return layerNorm(x, ids.length, `model.${part}.layernorm_embedding`);
  }
  function encode(ids) {
    const n = ids.length;
    const H = config.encoder_attention_heads;
    let h = embed(ids, "encoder");
    for (let l = 0; l < config.encoder_layers; l++) {
      const p = `model.encoder.layers.${l}`;
      const a = `${p}.self_attn`;
      h = layerNorm(add(h, attend(a, H, proj(a, "q_proj", h, n), n, proj(a, "k_proj", h, n), proj(a, "v_proj", h, n), n)), n, `${p}.self_attn_layer_norm`);
      h = layerNorm(add(h, ffn(p, h, n, config.encoder_ffn_dim)), n, `${p}.final_layer_norm`);
    }
    return h;
  }
  function decoder(enc, nEnc) {
    const H = config.decoder_attention_heads;
    const layers = [];
    for (let l = 0; l < config.decoder_layers; l++) {
      const c = `model.decoder.layers.${l}.encoder_attn`;
      layers.push({ k: new Float32Array(limit * D), v: new Float32Array(limit * D), ck: proj(c, "k_proj", enc, nEnc), cv: proj(c, "v_proj", enc, nEnc) });
    }
    let n = 0;
    return function step(id) {
      let h = embed([id], "decoder", n);
      layers.forEach((L, l) => {
        const p = `model.decoder.layers.${l}`;
        const a = `${p}.self_attn`;
        L.k.set(proj(a, "k_proj", h, 1), n * D);
        L.v.set(proj(a, "v_proj", h, 1), n * D);
        h = layerNorm(add(h, attend(a, H, proj(a, "q_proj", h, 1), 1, L.k, L.v, n + 1, n)), 1, `${p}.self_attn_layer_norm`);
        const c = `${p}.encoder_attn`;
        h = layerNorm(add(h, attend(c, H, proj(c, "q_proj", h, 1), 1, L.ck, L.cv, nEnc)), 1, `${p}.encoder_attn_layer_norm`);
        h = layerNorm(add(h, ffn(p, h, 1, config.decoder_ffn_dim)), 1, `${p}.final_layer_norm`);
      });
      n++;
      let best = 0;
      let bestScore = -Infinity;
      for (let o = 0; o < vocab; o++) {
        let s = logitsBias ? logitsBias[o] : 0;
        for (let k = 0; k < D; k++) s += h[k] * shared[o * D + k];
        if (s > bestScore) {
          bestScore = s;
          best = o;
        }
      }
      return best;
    };
  }
  return function predict(word) {
    const ids = [BOS, ...[...word].map((g) => graphemeToToken.get(g) ?? 3), EOS].slice(0, positions);
    const step = decoder(encode(ids), ids.length);
    const out = [BOS];
    while (out.length < limit) {
      const next = out.length === limit - 1 ? EOS : step(out[out.length - 1]);
      out.push(next);
      if (next === EOS) break;
    }
    return out.filter((x) => x > 3).map((x) => phonemeChars[x] ?? "").join("");
  };
}

// node_modules/misaki-js/src/num2words-en.js
var ONES = [
  "zero",
  "one",
  "two",
  "three",
  "four",
  "five",
  "six",
  "seven",
  "eight",
  "nine",
  "ten",
  "eleven",
  "twelve",
  "thirteen",
  "fourteen",
  "fifteen",
  "sixteen",
  "seventeen",
  "eighteen",
  "nineteen"
];
var TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
var SCALES = [
  "",
  "thousand",
  "million",
  "billion",
  "trillion",
  "quadrillion",
  "quintillion",
  "sextillion",
  "septillion",
  "octillion",
  "nonillion"
];
var ORDS = {
  one: "first",
  two: "second",
  three: "third",
  four: "fourth",
  five: "fifth",
  six: "sixth",
  seven: "seventh",
  eight: "eighth",
  nine: "ninth",
  twelve: "twelfth"
};
function under1000(n) {
  const words = [];
  const h = Math.floor(n / 100);
  const r = n % 100;
  if (h) words.push(`${ONES[h]} hundred`);
  if (r) {
    if (h) words.push("and");
    words.push(r < 20 ? ONES[r] : TENS[Math.floor(r / 10)] + (r % 10 ? `-${ONES[r % 10]}` : ""));
  }
  return words.join(" ");
}
function cardinal(value) {
  let n = BigInt(value);
  if (n < 0n) return `minus ${cardinal(-n)}`;
  if (n < 1000n) return n === 0n ? "zero" : under1000(Number(n));
  const groups = [];
  while (n > 0n) {
    groups.push(Number(n % 1000n));
    n /= 1000n;
  }
  const parts = [];
  for (let i = groups.length - 1; i >= 0; i--) {
    if (!groups[i]) continue;
    const text = under1000(groups[i]) + (SCALES[i] ? ` ${SCALES[i]}` : "");
    if (i === 0 && groups[i] < 100 && parts.length) parts.push(`and ${text}`);
    else parts.push(text);
  }
  return parts.reduce((s, p) => s ? `${s}${p.startsWith("and ") ? " " : ", "}${p}` : p, "");
}
function ordinal(value) {
  const words = cardinal(value).split(" ");
  const last = words[words.length - 1].split("-");
  let w = last[last.length - 1];
  if (ORDS[w]) w = ORDS[w];
  else w = (w.endsWith("y") ? `${w.slice(0, -1)}ie` : w) + "th";
  last[last.length - 1] = w;
  words[words.length - 1] = last.join("-");
  return words.join(" ");
}
function year(value) {
  const val = Math.abs(value);
  const high = Math.floor(val / 100);
  const low = val % 100;
  let text;
  if (high === 0 || high % 10 === 0 && low < 10 || high >= 100) text = cardinal(val);
  else text = `${cardinal(high)} ${low === 0 ? "hundred" : low < 10 ? `oh-${cardinal(low)}` : cardinal(low)}`;
  return value < 0 ? `${text} BC` : text;
}
function decimal(s) {
  const x = Number(s);
  const repr = String(x);
  if (!repr.includes(".")) return cardinal(BigInt(Math.trunc(x)));
  const [pre, post] = repr.split(".");
  const head2 = pre === "-0" ? "minus zero" : cardinal(BigInt(pre));
  return [head2, "point", ...[...post].map((d) => ONES[Number(d)])].join(" ");
}

// node_modules/misaki-js/src/lexicon.js
var PRIMARY = "\u02C8";
var SECONDARY = "\u02CC";
var STRESSES = /* @__PURE__ */ new Set([SECONDARY, PRIMARY]);
var VOWELS = new Set("AIOQWYaiu\xE6\u0251\u0252\u0254\u0259\u025B\u025C\u026A\u028A\u028C\u1D7B");
var CONSONANTS = new Set("bdfhjklmnpstvwz\xF0\u014B\u0261\u0279\u027E\u0283\u0292\u02A4\u02A7\u03B8");
var US_TAUS = new Set("AIOWYiu\xE6\u0251\u0259\u025B\u026A\u0279\u028A\u028C");
var CURRENCIES = { $: ["dollar", "cent"], "\xA3": ["pound", "pence"], "\u20AC": ["euro", "cent"] };
var ORDINALS = /* @__PURE__ */ new Set(["st", "nd", "rd", "th"]);
var ADD_SYMBOLS = { ".": "dot", "/": "slash" };
var SYMBOLS = { "%": "percent", "&": "and", "+": "plus", "@": "at" };
var lower = (s) => s.toLowerCase();
var upper = (s) => s.toUpperCase();
var isLower = (s) => s === lower(s);
var isAlpha = (s) => /^\p{L}+$/u.test(s);
var isDigits = (s) => /^[0-9]+$/.test(s);
var capitalize = (s) => s ? upper(s[0]) + lower(s.slice(1)) : s;
var lexiconChars = (s) => /^[-'A-Za-z]*$/.test(s);
function applyStress(ps, stress) {
  const restress = (p) => {
    const chars = [...p];
    const pos = chars.map((c, i) => {
      if (!STRESSES.has(c)) return i;
      const j = chars.findIndex((v, k) => k >= i && VOWELS.has(v));
      return j < 0 ? i : j - 0.5;
    });
    return chars.map((c, i) => [pos[i], c]).sort((a, b) => a[0] - b[0] || (a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0)).map((x) => x[1]).join("");
  };
  const hasStress = () => [...STRESSES].some((s) => ps.includes(s));
  const hasVowel = () => [...ps].some((c) => VOWELS.has(c));
  if (stress == null) return ps;
  if (stress < -1) return ps.replaceAll(PRIMARY, "").replaceAll(SECONDARY, "");
  if (stress === -1 || (stress === 0 || stress === -0.5) && ps.includes(PRIMARY)) {
    return ps.replaceAll(SECONDARY, "").replaceAll(PRIMARY, SECONDARY);
  }
  if ((stress === 0 || stress === 0.5 || stress === 1) && !hasStress()) {
    return hasVowel() ? restress(SECONDARY + ps) : ps;
  }
  if (stress >= 1 && !ps.includes(PRIMARY) && ps.includes(SECONDARY)) return ps.replaceAll(SECONDARY, PRIMARY);
  if (stress > 1 && !hasStress()) return hasVowel() ? restress(PRIMARY + ps) : ps;
  return ps;
}
function growDictionary(obj) {
  const d = new Map(Object.entries(obj));
  const extra = /* @__PURE__ */ new Map();
  for (const [k, v] of d) {
    if (k.length < 2) continue;
    if (k === lower(k)) {
      if (k !== capitalize(k)) extra.set(capitalize(k), v);
    } else if (k === capitalize(lower(k))) {
      extra.set(lower(k), v);
    }
  }
  for (const [k, v] of d) extra.set(k, v);
  return extra;
}
function parentTag(tag) {
  if (tag == null) return tag;
  if (tag.startsWith("VB")) return "VERB";
  if (tag.startsWith("NN")) return "NOUN";
  if (tag.startsWith("ADV") || tag.startsWith("RB")) return "ADV";
  if (tag.startsWith("ADJ") || tag.startsWith("JJ")) return "ADJ";
  return tag;
}
var has = (o, k) => k != null && Object.hasOwn(o, k);
var Lexicon = class _Lexicon {
  /** @param {{gold: object, silver: object, british: boolean}} data — misaki's us_/gb_gold.json and silver.json */
  constructor({ gold, silver, british }) {
    this.british = british;
    this.capStresses = [0.5, 2];
    this.golds = growDictionary(gold);
    this.silvers = growDictionary(silver);
  }
  getNNP(word) {
    const ps = [];
    for (const c of word) {
      if (!isAlpha(c)) continue;
      const p = this.golds.get(upper(c));
      if (p == null) return [null, null];
      ps.push(p);
    }
    const s = applyStress(ps.join(""), 0);
    const i = s.lastIndexOf(SECONDARY);
    return [i < 0 ? s : s.slice(0, i) + PRIMARY + s.slice(i + 1), 3];
  }
  getSpecialCase(word, tag, stress, ctx) {
    const t = tag ?? "";
    if (tag === "ADD" && has(ADD_SYMBOLS, word)) return this.lookup(ADD_SYMBOLS[word], null, -0.5, ctx);
    if (has(SYMBOLS, word)) return this.lookup(SYMBOLS[word], null, null, ctx);
    const stripped = word.replace(/^\.+|\.+$/g, "");
    if (stripped.includes(".") && isAlpha(word.replaceAll(".", "")) && Math.max(...word.split(".").map((x) => x.length)) < 3) return this.getNNP(word);
    if (word === "a" || word === "A") return [tag === "DT" ? "\u0250" : "\u02C8A", 4];
    if (["am", "Am", "AM"].includes(word)) {
      if (t.startsWith("NN")) return this.getNNP(word);
      if (ctx.futureVowel == null || word !== "am" || stress && stress > 0) return [this.golds.get("am"), 4];
      return ["\u0250m", 4];
    }
    if (["an", "An", "AN"].includes(word)) {
      if (word === "AN" && t.startsWith("NN")) return this.getNNP(word);
      return ["\u0250n", 4];
    }
    if (word === "I" && tag === "PRP") return [`${SECONDARY}I`, 4];
    if (["by", "By", "BY"].includes(word) && parentTag(tag) === "ADV") return ["b\u02C8I", 4];
    if (word === "to" || word === "To" || word === "TO" && (tag === "TO" || tag === "IN")) {
      return [ctx.futureVowel == null ? this.golds.get("to") : ctx.futureVowel ? "t\u028A" : "t\u0259", 4];
    }
    if (word === "in" || word === "In" || word === "IN" && tag !== "NNP") {
      return [(ctx.futureVowel == null || tag !== "IN" ? PRIMARY : "") + "\u026An", 4];
    }
    if (word === "the" || word === "The" || word === "THE" && tag === "DT") return [ctx.futureVowel === true ? "\xF0i" : "\xF0\u0259", 4];
    if (tag === "IN" && /^vs\.?$/i.test(word)) return this.lookup("versus", null, null, ctx);
    if (["used", "Used", "USED"].includes(word)) {
      const u = this.golds.get("used");
      return [(tag === "VBD" || tag === "JJ") && ctx.futureTo ? u.VBD : u.DEFAULT, 4];
    }
    return [null, null];
  }
  isKnown(word) {
    if (this.golds.has(word) || has(SYMBOLS, word) || this.silvers.has(word)) return true;
    if (!isAlpha(word) || !lexiconChars(word)) return false;
    if (word.length === 1) return true;
    if (word === upper(word) && this.golds.has(lower(word))) return true;
    return word.slice(1) === upper(word.slice(1));
  }
  lookup(word, tag, stress, ctx) {
    let isNNP = null;
    if (word === upper(word) && !this.golds.has(word)) {
      word = lower(word);
      isNNP = tag === "NNP";
    }
    let ps = this.golds.get(word) ?? null;
    let rating = 4;
    if (ps == null && !isNNP) {
      ps = this.silvers.get(word) ?? null;
      rating = 3;
    }
    if (ps && typeof ps === "object") {
      if (ctx && ctx.futureVowel == null && has(ps, "None")) tag = "None";
      else if (!has(ps, tag)) tag = parentTag(tag);
      ps = has(ps, tag) ? ps[tag] : ps.DEFAULT;
    }
    if (ps == null || isNNP && !ps.includes(PRIMARY)) {
      const [p, r] = this.getNNP(word);
      if (p != null) return [p, r];
      ps = null;
    }
    return [ps == null ? null : applyStress(ps, stress), rating];
  }
  _s(stem) {
    if (!stem) return null;
    const last = stem[stem.length - 1];
    if ("ptkf\u03B8".includes(last)) return `${stem}s`;
    if ("sz\u0283\u0292\u02A7\u02A4".includes(last)) return `${stem}${this.british ? "\u026A" : "\u1D7B"}z`;
    return `${stem}z`;
  }
  stemS(word, tag, stress, ctx) {
    if (word.length < 3 || !word.endsWith("s")) return [null, null];
    let stem;
    if (!word.endsWith("ss") && this.isKnown(word.slice(0, -1))) stem = word.slice(0, -1);
    else if ((word.endsWith("'s") || word.length > 4 && word.endsWith("es") && !word.endsWith("ies")) && this.isKnown(word.slice(0, -2))) stem = word.slice(0, -2);
    else if (word.length > 4 && word.endsWith("ies") && this.isKnown(`${word.slice(0, -3)}y`)) stem = `${word.slice(0, -3)}y`;
    else return [null, null];
    const [ps, rating] = this.lookup(stem, tag, stress, ctx);
    return [this._s(ps), rating];
  }
  _ed(stem) {
    if (!stem) return null;
    const last = stem[stem.length - 1];
    if ("pkf\u03B8\u0283s\u02A7".includes(last)) return `${stem}t`;
    if (last === "d") return `${stem}${this.british ? "\u026A" : "\u1D7B"}d`;
    if (last !== "t") return `${stem}d`;
    if (this.british || stem.length < 2) return `${stem}\u026Ad`;
    if (US_TAUS.has(stem[stem.length - 2])) return `${stem.slice(0, -1)}\u027E\u1D7Bd`;
    return `${stem}\u1D7Bd`;
  }
  stemEd(word, tag, stress, ctx) {
    if (word.length < 4 || !word.endsWith("d")) return [null, null];
    let stem;
    if (!word.endsWith("dd") && this.isKnown(word.slice(0, -1))) stem = word.slice(0, -1);
    else if (word.length > 4 && word.endsWith("ed") && !word.endsWith("eed") && this.isKnown(word.slice(0, -2))) stem = word.slice(0, -2);
    else return [null, null];
    const [ps, rating] = this.lookup(stem, tag, stress, ctx);
    return [this._ed(ps), rating];
  }
  _ing(stem) {
    if (!stem) return null;
    const last = stem[stem.length - 1];
    if (this.british) {
      if (last === "\u0259" || last === "\u02D0") return null;
    } else if (stem.length > 1 && last === "t" && US_TAUS.has(stem[stem.length - 2])) {
      return `${stem.slice(0, -1)}\u027E\u026A\u014B`;
    }
    return `${stem}\u026A\u014B`;
  }
  stemIng(word, tag, stress, ctx) {
    if (word.length < 5 || !word.endsWith("ing")) return [null, null];
    let stem;
    if (word.length > 5 && this.isKnown(word.slice(0, -3))) stem = word.slice(0, -3);
    else if (this.isKnown(`${word.slice(0, -3)}e`)) stem = `${word.slice(0, -3)}e`;
    else if (word.length > 5 && /([bcdgklmnprstvxz])\1ing$|cking$/.test(word) && this.isKnown(word.slice(0, -4))) stem = word.slice(0, -4);
    else return [null, null];
    const [ps, rating] = this.lookup(stem, tag, stress, ctx);
    return [this._ing(ps), rating];
  }
  getWord(word, tag, stress, ctx) {
    const special = this.getSpecialCase(word, tag, stress, ctx);
    if (special[0] != null) return special;
    const wl = lower(word);
    if (word.length > 1 && isAlpha(word.replaceAll("'", "")) && word !== wl && (tag !== "NNP" || word.length > 7) && !this.golds.has(word) && !this.silvers.has(word) && (word === upper(word) || word.slice(1) === lower(word.slice(1))) && (this.golds.has(wl) || this.silvers.has(wl) || [this.stemS, this.stemEd, this.stemIng].some((fn) => fn.call(this, wl, tag, stress, ctx)[0]))) {
      word = wl;
    }
    if (this.isKnown(word)) return this.lookup(word, tag, stress, ctx);
    if (word.endsWith("s'") && this.isKnown(`${word.slice(0, -2)}'s`)) return this.lookup(`${word.slice(0, -2)}'s`, tag, stress, ctx);
    if (word.endsWith("'") && this.isKnown(word.slice(0, -1))) return this.lookup(word.slice(0, -1), tag, stress, ctx);
    let r = this.stemS(word, tag, stress, ctx);
    if (r[0] != null) return r;
    r = this.stemEd(word, tag, stress, ctx);
    if (r[0] != null) return r;
    r = this.stemIng(word, tag, stress == null ? 0.5 : stress, ctx);
    if (r[0] != null) return r;
    return [null, null];
  }
  static isCurrency(word) {
    if (!word.includes(".")) return true;
    if (word.split(".").length > 2) return false;
    const cents = word.split(".")[1];
    return cents.length < 3;
  }
  getNumber(word, currency, isHead) {
    const m = word.match(/[a-z']+$/);
    const suffix = m ? m[0] : null;
    if (suffix) word = word.slice(0, -suffix.length);
    const result = [];
    if (word.startsWith("-")) {
      result.push(this.lookup("minus", null, null, null));
      word = word.slice(1);
    }
    const extendNum = (num, escape = false) => {
      const splits = (escape ? num : cardinal(num)).split(/[^a-z]+/);
      for (const w of splits) {
        if (w !== "and") result.push(this.lookup(w, null, w === "point" ? -2 : null, null));
      }
    };
    if (isDigits(word) && ORDINALS.has(suffix)) {
      extendNum(ordinal(word), true);
    } else if (!result.length && word.length === 4 && !has(CURRENCIES, currency) && isDigits(word)) {
      extendNum(year(Number(word)), true);
    } else if (!isHead && !word.includes(".")) {
      const num = word.replaceAll(",", "");
      if (num[0] === "0" || num.length > 3) {
        for (const n of num) extendNum(n);
      } else if (num.length === 3 && !num.endsWith("00")) {
        extendNum(num[0]);
        if (num[1] === "0") {
          result.push(this.lookup("O", null, -2, null));
          extendNum(num[2]);
        } else {
          extendNum(num.slice(1));
        }
      } else {
        extendNum(num);
      }
    } else if (word.split(".").length > 2 || !isHead) {
      for (const num of word.replaceAll(",", "").split(".")) {
        if (!num) continue;
        if (num[0] === "0" || num.length !== 2 && [...num.slice(1)].some((n) => n !== "0")) {
          for (const n of num) extendNum(n);
        } else {
          extendNum(num);
        }
      }
    } else if (has(CURRENCIES, currency) && _Lexicon.isCurrency(word)) {
      const units = CURRENCIES[currency];
      let pairs = word.replaceAll(",", "").split(".").slice(0, 2).map((num, i) => [num ? Number(num) : 0, units[i]]);
      if (pairs.length > 1) {
        if (pairs[1][0] === 0) pairs = pairs.slice(0, 1);
        else if (pairs[0][0] === 0) pairs = pairs.slice(1);
      }
      pairs.forEach(([num, unit], i) => {
        if (i > 0) result.push(this.lookup("and", null, null, null));
        extendNum(num);
        result.push(Math.abs(num) !== 1 && unit !== "pence" ? this.stemS(`${unit}s`, null, null, null) : this.lookup(unit, null, null, null));
      });
    } else {
      let text;
      if (isDigits(word)) text = cardinal(word);
      else if (!word.includes(".")) {
        const n = word.replaceAll(",", "");
        text = ORDINALS.has(suffix) ? ordinal(n) : cardinal(n);
      } else {
        const w = word.replaceAll(",", "");
        text = w[0] === "." ? `point ${[...w.slice(1)].map((n) => cardinal(n)).join(" ")}` : decimal(w);
      }
      extendNum(text, true);
    }
    if (!result.length || result.some((r) => r[0] == null)) return [null, null];
    const ps = result.map((r) => r[0]).join(" ");
    const rating = Math.min(...result.map((r) => r[1]));
    if (suffix === "s" || suffix === "'s") return [this._s(ps), rating];
    if (suffix === "ed" || suffix === "'d") return [this._ed(ps), rating];
    if (suffix === "ing") return [this._ing(ps), rating];
    return [ps, rating];
  }
  appendCurrency(ps, currency) {
    if (!currency) return ps;
    const c = CURRENCIES[currency];
    const name = c ? this.stemS(`${c[0]}s`, null, null, null)[0] : null;
    return name ? `${ps} ${name}` : ps;
  }
  static isNumber(word, isHead) {
    if (![...word].some((c) => isDigits(c))) return false;
    for (const s of ["ing", "'d", "ed", "'s", ...ORDINALS, "s"]) {
      if (word.endsWith(s)) {
        word = word.slice(0, -s.length);
        break;
      }
    }
    return [...word].every((c, i) => isDigits(c) || c === "," || c === "." || isHead && i === 0 && c === "-");
  }
  /** Token {text, alias, tag, currency, stress, isHead} → [phonemes | null, rating]. */
  call(tk, ctx) {
    let word = (tk.alias ?? tk.text).replaceAll("\u2018", "'").replaceAll("\u2019", "'").normalize("NFKC");
    const stress = isLower(word) ? null : this.capStresses[word === upper(word) ? 1 : 0];
    const [ps, rating] = this.getWord(word, tk.tag, stress, ctx);
    if (ps != null) return [applyStress(this.appendCurrency(ps, tk.currency), tk.stress), rating];
    if (_Lexicon.isNumber(word, tk.isHead)) {
      const [p, r] = this.getNumber(word, tk.currency, tk.isHead);
      return [p == null ? null : applyStress(p, tk.stress), r];
    }
    return [null, null];
  }
};

// node_modules/misaki-js/src/g2p.js
var SUBTOKEN_RE = /^['‘’]+|\p{Lu}(?=\p{Lu}\p{Ll})|(?:^-)?(?:\d?[,.]?\d)+|[-_]+|['‘’]{2,}|\p{L}*?(?:['‘’]\p{L})*?\p{Ll}(?=\p{Lu})|\p{L}+(?:['‘’]\p{L})*|[^-_\p{L}'‘’\d]|['‘’]+$/gu;
var SUBTOKEN_JUNKS = new Set("',-._\u2018\u2019/");
var PUNCTS = new Set(';:,.!?\u2014\u2026"\u201C\u201D');
var NON_QUOTE_PUNCTS = new Set([...PUNCTS].filter((p) => !'"\u201C\u201D'.includes(p)));
var PUNCT_TAGS = /* @__PURE__ */ new Set([".", ",", "-LRB-", "-RRB-", "``", '""', "''", ":", "$", "#", "NFP"]);
var PUNCT_TAG_PHONEMES = { "-LRB-": "(", "-RRB-": ")", "``": "\u201C", '""': "\u201D", "''": "\u201D" };
var DIPHTHONGS = new Set("AIOQWY\u02A4\u02A7");
var stressWeight = (ps) => ps ? [...ps].reduce((a, c) => a + (DIPHTHONGS.has(c) ? 2 : 1), 0) : 0;
var subtokenize = (word) => word.match(SUBTOKEN_RE) ?? [];
var isSpace = (c) => /\s/.test(c);
var token = (o) => ({
  text: "",
  tag: null,
  whitespace: "",
  phonemes: null,
  rating: null,
  isHead: true,
  alias: null,
  stress: null,
  currency: null,
  prespace: false,
  ...o
});
function mergeTokens(tokens, unk) {
  const stress = new Set(tokens.map((t) => t.stress).filter((s) => s != null));
  const currency = tokens.map((t) => t.currency).filter((c) => c != null).sort();
  let phonemes = null;
  if (unk != null) {
    phonemes = "";
    for (const tk of tokens) {
      if (tk.prespace && phonemes && !isSpace(phonemes[phonemes.length - 1]) && tk.phonemes) phonemes += " ";
      phonemes += tk.phonemes == null ? unk : tk.phonemes;
    }
  }
  const weight = (t) => [...t.text].reduce((a, c) => a + (c === c.toLowerCase() ? 1 : 2), 0);
  const tagged = tokens.reduce((best, t) => weight(t) > weight(best) ? t : best, tokens[0]);
  return token({
    text: tokens.slice(0, -1).map((t) => t.text + t.whitespace).join("") + tokens[tokens.length - 1].text,
    tag: tagged.tag,
    whitespace: tokens[tokens.length - 1].whitespace,
    phonemes,
    isHead: tokens[0].isHead,
    stress: stress.size === 1 ? [...stress][0] : null,
    currency: currency.length ? currency[currency.length - 1] : null,
    prespace: tokens[0].prespace
  });
}
function retokenize(tokens) {
  const words = [];
  let currency = null;
  tokens.forEach((tok, i) => {
    const tks = tok.alias == null && tok.phonemes == null ? subtokenize(tok.text).map((t) => token({ text: t, tag: tok.tag, stress: tok.stress })) : [tok];
    if (!tks.length) return;
    tks[tks.length - 1].whitespace = tok.whitespace;
    tks.forEach((tk, j) => {
      if (tk.alias != null || tk.phonemes != null) {
      } else if (tk.tag === "$" && Object.hasOwn(CURRENCIES, tk.text)) {
        currency = tk.text;
        tk.phonemes = "";
        tk.rating = 4;
      } else if (tk.tag === ":" && (tk.text === "-" || tk.text === "\u2013")) {
        tk.phonemes = "\u2014";
        tk.rating = 3;
      } else if (PUNCT_TAGS.has(tk.tag) && ![...tk.text].every((c) => /[a-z]/.test(c.toLowerCase()))) {
        tk.phonemes = PUNCT_TAG_PHONEMES[tk.tag] ?? [...tk.text].filter((c) => PUNCTS.has(c)).join("");
        tk.rating = 4;
      } else if (currency != null) {
        if (tk.tag !== "CD") currency = null;
        else if (j + 1 === tks.length && (i + 1 === tokens.length || tokens[i + 1].tag !== "CD")) tk.currency = currency;
      } else if (j > 0 && j < tks.length - 1 && tk.text === "2" && isAlpha(tks[j - 1].text.slice(-1) + tks[j + 1].text[0])) {
        tk.alias = "to";
      }
      const last = words[words.length - 1];
      if (tk.alias != null || tk.phonemes != null) words.push(tk);
      else if (Array.isArray(last) && !last[last.length - 1].whitespace) {
        tk.isHead = false;
        last.push(tk);
      } else words.push(tk.whitespace ? tk : [tk]);
    });
  });
  return words.map((w) => Array.isArray(w) && w.length === 1 ? w[0] : w);
}
function tokenContext(ctx, ps, tk) {
  let vowel = ctx.futureVowel;
  if (ps) {
    for (const c of ps) {
      if (VOWELS.has(c) || CONSONANTS.has(c) || NON_QUOTE_PUNCTS.has(c)) {
        vowel = NON_QUOTE_PUNCTS.has(c) ? null : VOWELS.has(c);
        break;
      }
    }
  }
  const futureTo = tk.text === "to" || tk.text === "To" || tk.text === "TO" && (tk.tag === "TO" || tk.tag === "IN");
  return { futureVowel: vowel, futureTo };
}
function resolveTokens(tokens) {
  const text = tokens.slice(0, -1).map((t) => t.text + t.whitespace).join("") + tokens[tokens.length - 1].text;
  const classes = new Set([...text].filter((c) => !SUBTOKEN_JUNKS.has(c)).map((c) => isAlpha(c) ? 0 : isDigits(c) ? 1 : 2));
  const prespace = text.includes(" ") || text.includes("/") || classes.size > 1;
  tokens.forEach((tk, i) => {
    if (tk.phonemes == null) {
      if (i === tokens.length - 1 && NON_QUOTE_PUNCTS.has(tk.text)) {
        tk.phonemes = tk.text;
        tk.rating = 3;
      } else if ([...tk.text].every((c) => SUBTOKEN_JUNKS.has(c))) {
        tk.phonemes = "";
        tk.rating = 3;
      }
    } else if (i > 0) {
      tk.prespace = prespace;
    }
  });
  if (prespace) return;
  let idx = tokens.map((tk, i) => [tk.phonemes?.includes(PRIMARY) ? 1 : 0, stressWeight(tk.phonemes), i]).filter((x) => tokens[x[2]].phonemes);
  if (idx.length === 2 && tokens[idx[0][2]].text.length === 1) {
    const i = idx[1][2];
    tokens[i].phonemes = applyStress(tokens[i].phonemes, -0.5);
    return;
  }
  if (idx.length < 2 || idx.reduce((a, x) => a + x[0], 0) <= Math.floor((idx.length + 1) / 2)) return;
  idx = idx.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]).slice(0, Math.floor(idx.length / 2));
  for (const [, , i] of idx) tokens[i].phonemes = applyStress(tokens[i].phonemes, -0.5);
}
function createG2P({ lexicon, fallback = null, unk = "" }) {
  const lex = (tk, ctx) => lexicon.call(tk, ctx);
  const fb = (tk) => fallback ? [fallback(tk.text), 1] : [null, null];
  return function g2p(tagged) {
    const words = retokenize(tagged.map((t) => token({ text: t.text, tag: t.tag, whitespace: t.whitespace })));
    let ctx = { futureVowel: null, futureTo: false };
    for (let i = words.length - 1; i >= 0; i--) {
      const w = words[i];
      if (!Array.isArray(w)) {
        if (w.phonemes == null) [w.phonemes, w.rating] = lex({ ...w }, ctx);
        if (w.phonemes == null && fallback) [w.phonemes, w.rating] = fb(w);
        ctx = tokenContext(ctx, w.phonemes, w);
        continue;
      }
      let left = 0;
      let right = w.length;
      let shouldFallback = false;
      while (left < right) {
        const part = w.slice(left, right);
        const tk = part.some((t) => t.alias != null || t.phonemes != null) ? null : mergeTokens(part);
        const [ps, rating] = tk == null ? [null, null] : lex(tk, ctx);
        if (ps != null) {
          w[left].phonemes = ps;
          w[left].rating = rating;
          for (const x of w.slice(left + 1, right)) x.phonemes = "";
          ctx = tokenContext(ctx, ps, tk);
          right = left;
          left = 0;
        } else if (left + 1 < right) {
          left += 1;
        } else {
          right -= 1;
          const t = w[right];
          if (t.phonemes == null) {
            if ([...t.text].every((c) => SUBTOKEN_JUNKS.has(c))) {
              t.phonemes = "";
              t.rating = 3;
            } else if (fallback) {
              shouldFallback = true;
              break;
            }
          }
          left = 0;
        }
      }
      if (shouldFallback) {
        [w[0].phonemes, w[0].rating] = fb(mergeTokens(w));
        for (const x of w.slice(1)) x.phonemes = "";
      } else {
        resolveTokens(w);
      }
    }
    const tokens = words.map((w) => Array.isArray(w) ? mergeTokens(w, unk) : w);
    for (const tk of tokens) if (tk.phonemes) tk.phonemes = tk.phonemes.replaceAll("\u027E", "T").replaceAll("\u0294", "t");
    const phonemes = tokens.map((t) => (t.phonemes ?? unk) + (t.whitespace ? " " : "")).join("").trim();
    return { phonemes, tokens };
  };
}

// node_modules/misaki-js/src/normalize.js
var TLD = "com|org|net|edu|gov|io|ai|app|dev|info|biz|me|tv|co|us|uk|ru|de|fr|eu|ca|au|jp|cn|in";
var EMAIL = /[\p{L}\p{N}._%+-]+@[\p{L}\p{N}-]+(?:\.[\p{L}\p{N}-]+)+/gu;
var URL_RE = new RegExp(String.raw`\b(?:https?:\/\/)?(?:www\.)?[\p{L}\p{N}-]+(?:\.[\p{L}\p{N}-]+)*\.(?:${TLD})\b(?:\/[^\s"'<>()]*[^\s"'<>().,;:!?])?|\bhttps?:\/\/[^\s"'<>()]*[^\s"'<>().,;:!?]`, "giu");
var SPOKEN = { ".": " dot ", "/": " slash ", "@": " at ", _: " underscore ", "-": " dash ", ":": " colon ", "?": " question mark ", "=": " equals ", "&": " and ", "#": " hash ", "%": " percent ", "+": " plus " };
var speak = (s) => s.replace(/^www\./i, "w w w.").replace(/[./@_\-:?=&#%+]/g, (c) => SPOKEN[c]).replace(/\s+/g, " ").trim();
function time(h, m) {
  const hour = String(Number(h));
  if (m === "00") return `${hour} o'clock`;
  return m[0] === "0" ? `${hour} oh ${m[1]}` : `${hour} ${m}`;
}
var DENOMINATORS = {
  2: ["half", "halves"],
  3: ["third", "thirds"],
  4: ["quarter", "quarters"],
  5: ["fifth", "fifths"],
  6: ["sixth", "sixths"],
  8: ["eighth", "eighths"],
  10: ["tenth", "tenths"],
  16: ["sixteenth", "sixteenths"]
};
function fraction(m, a, b) {
  const d = DENOMINATORS[Number(b)];
  if (!d || Number(a) === 0 || Number(a) >= 100) return m;
  return `${a} ${Number(a) === 1 ? d[0] : d[1]}`;
}
function normalize(text) {
  return text.replace(/\bSt\.(?= \p{Lu})/gu, "Saint").replace(/(?<=\p{Lu}\p{Ll}+ )St(\.?)(?=[\s,;:!?)]|$)/gu, "Street$1").replace(/\bMt\.(?= \p{Lu})/gu, "Mount").replace(/\bFt\.(?= \p{Lu})/gu, "Fort").replace(/(?<![\d/.])\b(\d+)\/(\d+)\b(?!\/\d)/g, fraction).replace(EMAIL, (m) => ` ${speak(m)} `).replace(URL_RE, (m) => ` ${speak(m.replace(/^https?:\/\//i, "").replace(/\/$/, ""))} `).replace(/(?<![\d:])\b([01]?\d|2[0-3]):([0-5]\d)\b(?!:\d)/g, (_, h, m) => time(h, m)).replace(/(?<![\d:.])\b(\d+):(\d+)\b(?![:.]\d)/g, "$1 to $2").replace(/\s*([—–])\s*/g, " $1 ").replace(/ {2,}/g, " ").replace(/ ([,.;!?])/g, "$1");
}

// node_modules/misaki-js/src/tagger.js
var START = ["-START-", "-START2-"];
var END = ["-END-", "-END2-"];
var isUpperChar = (c) => c !== c.toLowerCase() && c === c.toUpperCase();
var isLowerChar = (c) => c !== c.toUpperCase() && c === c.toLowerCase();
function shape(w) {
  const out = [];
  for (const c of w) {
    const s = isUpperChar(c) ? "X" : isLowerChar(c) ? "x" : /\p{Nd}/u.test(c) ? "d" : c;
    if (out.length >= 3 && out[out.length - 1] === s && out[out.length - 2] === s && out[out.length - 3] === s) continue;
    out.push(s);
  }
  return out.join("");
}
function norm(w) {
  if (/^\p{Nd}{4}$/u.test(w)) return "!YEAR";
  if (/^[\p{Nd}.,]+$/u.test(w) && /\p{Nd}/u.test(w)) return "!DIGITS";
  return w.toLowerCase();
}
var tail = (s, n) => [...s].slice(-n).join("");
var head = (s, n) => [...s].slice(0, n).join("");
function features(words, i, p1, p2) {
  const j = i + 2;
  const w = words[j];
  const n = norm(w);
  const sh = shape(w);
  const pw1 = norm(words[j - 1]);
  const pw2 = norm(words[j - 2]);
  const nw1 = norm(words[j + 1]);
  return [
    "b",
    `w ${n}`,
    `s3 ${tail(n, 3)}`,
    `s2 ${tail(n, 2)}`,
    `s1 ${tail(n, 1)}`,
    `r1 ${head(n, 1)}`,
    `r2 ${head(n, 2)}`,
    `sh ${sh}`,
    `shf ${sh} ${i === 0 ? "F" : "M"}`,
    `wc ${w}`,
    `t1 ${p1}`,
    `t2 ${p2}`,
    `t12 ${p1} ${p2}`,
    `t1w ${p1} ${n}`,
    `w1 ${pw1}`,
    `w1s ${tail(pw1, 3)}`,
    `w2 ${pw2}`,
    `n1 ${nw1}`,
    `n1s ${tail(nw1, 3)}`,
    `n1sh ${shape(words[j + 1])}`,
    `n2 ${norm(words[j + 2])}`,
    `wn1 ${n} ${nw1}`,
    `w1w ${pw1} ${n}`
  ];
}
function createTagger(model) {
  const tagdict = new Map(Object.entries(model.tagdict));
  const tags = [...model.tags].sort();
  const index = new Map(tags.map((t, i) => [t, i]));
  const weights = /* @__PURE__ */ new Map();
  for (const [f, ws] of Object.entries(model.weights)) {
    const keys = Object.keys(ws);
    weights.set(f, { idx: Uint8Array.from(keys, (t) => index.get(t)), w: Float32Array.from(keys, (t) => ws[t]) });
  }
  const punct = new Set([".", ",", ":", "``", "''", "-LRB-", "-RRB-", "HYPH", "NFP", "$", "#"].map((t) => index.get(t)));
  function predict(feats, alnum) {
    const scores = new Float64Array(tags.length);
    for (const f of feats) {
      const ws = weights.get(f);
      if (ws) for (let k = 0; k < ws.idx.length; k++) scores[ws.idx[k]] += ws.w[k];
    }
    let best = -1;
    for (let k = 0; k < tags.length; k++) {
      if (alnum && punct.has(k)) continue;
      if (best < 0 || scores[k] >= scores[best]) best = k;
    }
    return tags[best];
  }
  const rule = (w) => {
    if (/^(?:[A-Z]{1,2})?[$£€¥₽₹₩]$/u.test(w)) return "$";
    if (/^(?:https?:\/\/|www\.)\S+$|^[^\s@]+@[^\s@]+\.[^\s@]+$/iu.test(w)) return "ADD";
    return null;
  };
  return function tag(words) {
    const padded = [...START, ...words, ...END];
    let [p1, p2] = START;
    return words.map((w, i) => {
      const t = rule(w) ?? tagdict.get(w) ?? predict(features(padded, i, p1, p2), /[\p{L}\p{N}]/u.test(w));
      p2 = p1;
      p1 = t;
      return t;
    });
  };
}

// node_modules/misaki-js/src/tokenizer.js
function pyRegex(src) {
  let out = "";
  let inClass = false;
  for (let i = 0; i < src.length; i++) {
    const c = src[i];
    if (c === "\\") {
      const n = src[i + 1];
      i++;
      if (n === "U") {
        out += `\\u{${src.slice(i + 1, i + 9).replace(/^0+/, "") || "0"}}`;
        i += 8;
      } else if (n === "w") out += inClass ? "\\p{L}\\p{N}_" : "[\\p{L}\\p{N}_]";
      else if (n === "W") out += inClass ? "\\P{L}" : "[^\\p{L}\\p{N}_]";
      else if (n === "d") out += "\\p{Nd}";
      else if (n === "D") out += "\\P{Nd}";
      else if (/[A-Za-z0-9]/.test(n)) out += `\\${n}`;
      else if ("^$\\.*+?()[]{}|/".includes(n) || inClass && n === "-") out += `\\${n}`;
      else out += n;
      continue;
    }
    if (!inClass && c === "(" && src.startsWith("(?u)", i)) {
      i += 3;
      continue;
    }
    if (c === "[" && !inClass) inClass = true;
    else if (c === "]" && inClass) inClass = false;
    else if (c === "[" && inClass) {
      out += "\\[";
      continue;
    }
    out += c;
  }
  return out;
}
function createTokenizer(rules) {
  const prefixRe = new RegExp(pyRegex(rules.prefix), "u");
  const suffixRe = new RegExp(pyRegex(rules.suffix), "u");
  const infixRe = new RegExp(pyRegex(rules.infix), "gu");
  const urlRe = rules.url ? new RegExp(pyRegex(rules.url), "u") : null;
  const specials = new Map(Object.entries(rules.specials));
  const findPrefix = (s) => {
    const m = prefixRe.exec(s);
    return m && m.index === 0 ? m[0].length : 0;
  };
  const findSuffix = (s) => {
    const m = suffixRe.exec(s);
    return m ? m[0].length : 0;
  };
  const findInfix = (s) => [...s.matchAll(infixRe)];
  function splitAffixes(string, prefixes, suffixes, withSpecials) {
    let lastSize = -1;
    while (string && string.length !== lastSize) {
      if (withSpecials && specials.has(string)) break;
      lastSize = string.length;
      const preLen = findPrefix(string);
      let prefix;
      let minusPre;
      if (preLen) {
        prefix = string.slice(0, preLen);
        minusPre = string.slice(preLen);
        if (minusPre && withSpecials && specials.has(minusPre)) {
          string = minusPre;
          prefixes.push(prefix);
          break;
        }
      }
      const sufLen = findSuffix(string.slice(preLen));
      let suffix;
      let minusSuf;
      if (sufLen) {
        suffix = string.slice(-sufLen);
        minusSuf = string.slice(0, -sufLen);
        if (minusSuf && withSpecials && specials.has(minusSuf)) {
          string = minusSuf;
          suffixes.push(suffix);
          break;
        }
      }
      if (preLen && sufLen && preLen + sufLen <= string.length) {
        string = string.slice(preLen, -sufLen);
        prefixes.push(prefix);
        suffixes.push(suffix);
      } else if (preLen) {
        string = minusPre;
        prefixes.push(prefix);
      } else if (sufLen) {
        string = minusSuf;
        suffixes.push(suffix);
      }
      if (string && withSpecials && specials.has(string)) break;
    }
    return string;
  }
  function attach(out, string, prefixes, suffixes, withSpecials) {
    out.push(...prefixes);
    if (string) {
      if (withSpecials && specials.has(string)) out.push(...specials.get(string));
      else if (urlRe && urlRe.test(string)) out.push(string);
      else {
        const matches = findInfix(string);
        if (!matches.length) out.push(string);
        else {
          let start = 0;
          for (const m of matches) {
            const s = m.index;
            const e = s + m[0].length;
            if (s === 0) continue;
            if (s !== start) out.push(string.slice(start, s));
            if (s !== e) out.push(string.slice(s, e));
            start = e;
          }
          if (string.slice(start)) out.push(string.slice(start));
        }
      }
    }
    out.push(...suffixes.reverse());
  }
  function tokenizeSpan(span, withSpecials = true) {
    if (withSpecials && specials.has(span)) return [...specials.get(span)];
    const out = [];
    const prefixes = [];
    const suffixes = [];
    const rest = splitAffixes(span, prefixes, suffixes, withSpecials);
    attach(out, rest, prefixes, suffixes, withSpecials);
    return out;
  }
  const affixed = /* @__PURE__ */ new Map();
  for (const key of rules.affixed) {
    const seq = tokenizeSpan(key, false);
    if (seq.length < 2 && seq[0] === key) continue;
    const first = seq[0];
    if (!affixed.has(first)) affixed.set(first, []);
    affixed.get(first).push({ key, seq });
  }
  function applySpecials(tokens) {
    if (!affixed.size) return tokens;
    const matches = [];
    tokens.forEach((t, i2) => {
      for (const { key, seq } of affixed.get(t.text) ?? []) {
        if (i2 + seq.length > tokens.length) continue;
        if (seq.every((s, k) => tokens[i2 + k].text === s)) matches.push({ start: i2, end: i2 + seq.length, key });
      }
    });
    if (!matches.length) return tokens;
    matches.sort((a, b) => a.end - a.start - (b.end - b.start) || a.start - b.start);
    const seen = /* @__PURE__ */ new Set();
    const keep = [];
    for (let k = matches.length - 1; k >= 0; k--) {
      const m = matches[k];
      if (seen.has(m.start) || seen.has(m.end - 1)) continue;
      keep.push(m);
      for (let s = m.start; s < m.end; s++) seen.add(s);
    }
    keep.sort((a, b) => a.start - b.start);
    const out = [];
    let i = 0;
    for (const m of keep) {
      while (i < m.start) out.push(tokens[i++]);
      const orths = specials.get(m.key);
      const ws = tokens[m.end - 1].whitespace;
      orths.forEach((o, k) => out.push({ text: o, whitespace: k === orths.length - 1 ? ws : "" }));
      i = m.end;
    }
    while (i < tokens.length) out.push(tokens[i++]);
    return out;
  }
  return function tokenize(text) {
    const tokens = [];
    const push = (span) => {
      for (const t of tokenizeSpan(span)) tokens.push({ text: t, whitespace: "" });
    };
    if (!text) return tokens;
    let start = 0;
    let inWs = /\s/u.test(text[0]);
    const chars = [...text];
    let pos = 0;
    for (const uc of chars) {
      const ws = /\s/u.test(uc);
      if (ws !== inWs) {
        if (start < pos) push(text.slice(start, pos));
        if (uc === " ") {
          if (tokens.length) tokens[tokens.length - 1].whitespace = " ";
          start = pos + 1;
        } else {
          start = pos;
        }
        inWs = !inWs;
      }
      pos += uc.length;
    }
    if (start < pos) {
      push(text.slice(start));
      if (text[text.length - 1] === " " && !inWs) tokens[tokens.length - 1].whitespace = " ";
    }
    return applySpecials(tokens);
  };
}

// node_modules/misaki-js/src/index.js
function createEnglishG2P({ json, binary }) {
  let shared = null;
  const accents = /* @__PURE__ */ new Map();
  const loadShared = () => shared ??= Promise.all([json("spacy-tokenizer.json"), json("tagger.json")]).then(([rules, model]) => ({ tokenize: createTokenizer(rules), tag: createTagger(model) }));
  return function load(accent) {
    if (accent !== "us" && accent !== "gb") return Promise.reject(new Error(`misaki-js: unknown accent ${accent}`));
    if (!accents.has(accent)) {
      accents.set(accent, Promise.all([
        loadShared(),
        json(`${accent}_gold.json`),
        json(`${accent}_silver.json`),
        json(`bart-${accent}.json`),
        binary(`bart-${accent}.bin`)
      ]).then(([{ tokenize, tag }, gold, silver, manifest, weights]) => {
        const g2p = createG2P({
          lexicon: new Lexicon({ gold, silver, british: accent === "gb" }),
          fallback: createBart(manifest, new Float32Array(weights))
        });
        return (text) => {
          const tokens = tokenize(normalize(text));
          const tags = tag(tokens.map((t) => t.text));
          return g2p(tokens.map((t, i) => ({ ...t, tag: tags[i] }))).phonemes;
        };
      }));
      accents.get(accent).catch(() => accents.delete(accent));
    }
    return accents.get(accent);
  };
}
function fromUrl(base, { fetch: get = globalThis.fetch } = {}) {
  const root = new URL(base, globalThis.location?.href);
  const file = async (name) => {
    const res = await get(new URL(name, root));
    if (!res.ok) throw new Error(`misaki-js: HTTP ${res.status} for ${name}`);
    return res;
  };
  return createEnglishG2P({
    json: async (name) => (await file(name)).json(),
    binary: async (name) => (await file(name)).arrayBuffer()
  });
}
export {
  Lexicon,
  createBart,
  createEnglishG2P,
  createG2P,
  createTagger,
  createTokenizer,
  fromUrl,
  normalize
};
