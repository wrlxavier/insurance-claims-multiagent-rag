// M6-03 local demo UI. Vanilla ES module, no dependencies, no build.
// Drives the real /v1 assessment API; /demo/api adds the curated examples,
// the citation -> full-clause join, and the live pipeline-progress read.
// UI language: pt-BR. Zero changes to API contracts or endpoints.

const POLL_MS = 2500;
const MAX_WAIT_MS = 5 * 60 * 1000;
const RECENTS_KEY = "demo.recents";

// ---------------------------------------------------------------------------
// DOM & SVG helpers — children are appended as text unless they are Nodes
// ---------------------------------------------------------------------------
function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k === "value") el.value = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "dataset") Object.assign(el.dataset, v);
    else el.setAttribute(k, v);
  }
  for (const kid of kids.flat()) {
    if (kid == null || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

function svgEl(viewBox, width, height, paths, attrs = {}) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", viewBox);
  svg.setAttribute("width", String(width));
  svg.setAttribute("height", String(height));
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  for (const [k, v] of Object.entries(attrs)) svg.setAttribute(k, String(v));
  for (const [tag, pAttrs] of paths) {
    const node = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(pAttrs)) node.setAttribute(k, String(v));
    svg.appendChild(node);
  }
  return svg;
}

const iconCheck = (size = 13) =>
  svgEl("0 0 24 24", size, size, [["polyline", { points: "20 6 9 17 4 12" }]], {
    "stroke-width": 2.4,
  });

const iconSkip = (size = 12) =>
  svgEl("0 0 24 24", size, size, [["line", { x1: "5", y1: "12", x2: "19", y2: "12" }]]);

const iconCopy = (size = 13) =>
  svgEl("0 0 24 24", size, size, [
    ["rect", { x: "9", y: "9", width: "13", height: "13", rx: "2", ry: "2" }],
    ["path", { d: "M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" }],
  ]);

const iconChevron = (size = 16) =>
  svgEl("0 0 24 24", size, size, [["polyline", { points: "6 9 12 15 18 9" }]], {
    class: "audit-chevron",
  });

const svgForkIn = (stateClass = "") =>
  svgEl(
    "0 0 18 52",
    18,
    52,
    [["path", { d: "M0 26 H9 M9 13 V39 M9 13 H18 M9 39 H18" }]],
    {
      class: `dag-bracket${stateClass ? ` dag-bracket--${stateClass}` : ""}`,
      "stroke-width": "1.5",
    },
  );

const svgForkOut = (stateClass = "") =>
  svgEl(
    "0 0 18 52",
    18,
    52,
    [["path", { d: "M0 13 H9 M0 39 H9 M9 13 V39 M9 26 H18" }]],
    {
      class: `dag-bracket${stateClass ? ` dag-bracket--${stateClass}` : ""}`,
      "stroke-width": "1.5",
    },
  );

const $ = (sel) => document.querySelector(sel);

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.hidden = true), 2800);
}

async function copyText(text, label = "ID copiado") {
  try {
    await navigator.clipboard.writeText(text);
    toast(label);
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      toast(label);
    } catch {
      toast("Não foi possível copiar.");
    }
    document.body.removeChild(ta);
  }
}

// ---------------------------------------------------------------------------
// API client
// ---------------------------------------------------------------------------
class ApiError extends Error {
  constructor(status, code, message, details) {
    super(message || `HTTP ${status}`);
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

async function apiFetch(path, opts) {
  let res;
  try {
    res = await fetch(path, {
      headers: { "content-type": "application/json" },
      ...opts,
    });
  } catch {
    throw new ApiError(0, "unreachable", "API inacessível — verifique se o serviço está no ar.");
  }
  const bodyText = await res.text();
  let body = null;
  try {
    body = bodyText ? JSON.parse(bodyText) : null;
  } catch {
    /* leave body null */
  }
  if (!res.ok) {
    const e = body && body.error;
    throw new ApiError(
      res.status,
      e ? e.code : "http_error",
      e ? e.message : `Erro HTTP ${res.status}`,
      e ? e.details : null,
    );
  }
  return body;
}

const errText = (e) => (e instanceof ApiError ? e.message : String(e));

// ---------------------------------------------------------------------------
// Local recents (localStorage) — preserves in-flight/failed runs and
// submitted context (policy_ref, narrative excerpt) for progress view.
// ---------------------------------------------------------------------------
function recents() {
  try {
    return JSON.parse(localStorage.getItem(RECENTS_KEY) || "[]");
  } catch {
    return [];
  }
}

function getRecent(assessmentId) {
  return recents().find((r) => r.assessment_id === assessmentId) || null;
}

function upsertRecent(entry) {
  try {
    const existing = getRecent(entry.assessment_id) || {};
    const merged = {
      ...existing,
      ...Object.fromEntries(Object.entries(entry).filter(([, v]) => v !== undefined)),
      at: entry.at || existing.at || Date.now(),
    };
    const list = recents().filter((r) => r.assessment_id !== entry.assessment_id);
    list.unshift(merged);
    localStorage.setItem(RECENTS_KEY, JSON.stringify(list.slice(0, 30)));
  } catch {
    /* private mode — ignore */
  }
}

// ---------------------------------------------------------------------------
// Centralized pt-BR translation & formatting layer
// ---------------------------------------------------------------------------
const STATUS_LABEL = {
  pending: "Na fila",
  running: "Em análise",
  awaiting_review: "Aguardando revisão",
  decided: "Decidido",
  failed: "Falha na execução",
};

const VERDICT_LABEL = {
  compatible: "Compatível",
  incompatible: "Incompatível",
  insufficient_information: "Informação insuficiente",
};

const CLAUSE_TYPE_LABEL = {
  coverage: "Cobertura",
  exclusion: "Exclusão",
  definition: "Definição",
  condition: "Condição",
  procedure: "Procedimento",
  other: "Cláusula geral",
};

const DECISION_LABEL = {
  approve: "Aprovado",
  edit: "Editado",
  reject: "Rejeitado",
};

const SEVERITY_LABEL = {
  info: "Informativo",
  attention: "Atenção",
};

const FLAG_SOURCE_LABEL = {
  deterministic: "Regra determinística",
  llm: "LLM (análise semântica)",
};

const CHECK_LABEL = {
  date_in_future: "Data no futuro",
  event_date_far_past: "Data muito antiga",
  amount_non_positive: "Valor não positivo",
  amount_implausibly_low: "Valor implausivelmente baixo",
  amount_implausibly_high: "Valor implausivelmente alto",
  field_contradicts_missing_info_tag: "Campo contradiz pendência informada",
  product_line_contradicts_event: "Ramo do produto incompatível com o evento",
  narrative_coherence: "Coerência narrativa",
  description_event_type_mismatch: "Descrição diverge do tipo de evento",
  unexpected_vagueness: "Relato com poucos detalhes",
};

const NODE_LABEL = {
  intake: "Intake",
  clarification: "Esclarecimento",
  clarification_exhausted: "Esclarecimento esgotado",
  retrieval: "Retrieval",
  compatibility: "Compatibilidade",
  consistency: "Consistência",
  injection_scan: "Prompt Injection Scan",
  recommendation: "Recomendação",
  human_review: "Checkpoint HITL",
};

const ACTION_LABEL = {
  extract_entities: "Entidades extraídas",
  generate_questions: "Perguntas geradas",
  exhaust_clarification_budget: "Limite de esclarecimento atingido",
  retrieve_clauses: "Retrieval de cláusulas",
  assess: "Compatibilidade avaliada",
  deterministic_checks: "Checks determinísticos",
  semantic_judgement: "Julgamento semântico",
  flagged: "Trecho sinalizado",
  scan_clean: "Scan sem alertas",
  skipped_disabled: "Ignorado (desativado)",
  consolidate: "Recomendação consolidada",
  persist_audit_trail_failed: "Falha ao persistir Audit Trail",
};

const MISSING_LABEL = {
  ambito_geografico: "Abrangência geográfica",
  uso_do_veiculo: "Uso do veículo",
  data_evento_vigencia: "Data do evento × vigência da apólice",
  valor_franquia_limite: "Valor / franquia / limite",
  tipo_evento_condicao: "Tipo de evento / condição",
};

const POST_CLARIFICATION_NODES = [
  "retrieval",
  "compatibility",
  "consistency",
  "injection_scan",
  "recommendation",
  "human_review",
];

const POST_RETRIEVAL_NODES = [
  "compatibility",
  "consistency",
  "injection_scan",
  "recommendation",
  "human_review",
];

const POST_PARALLEL_NODES = ["recommendation", "human_review"];

const DATE_FMT = new Intl.DateTimeFormat("pt-BR", {
  dateStyle: "short",
  timeStyle: "medium",
});
const DATE_ONLY_FMT = new Intl.DateTimeFormat("pt-BR", { dateStyle: "short" });
const TIME_ONLY_FMT = new Intl.DateTimeFormat("pt-BR", { timeStyle: "medium" });
const INT_FMT = new Intl.NumberFormat("pt-BR");

const statusText = (s) => (s == null ? "—" : STATUS_LABEL[s] || s);
const verdictText = (v) => (v == null ? "—" : VERDICT_LABEL[v] || v);
const decisionText = (d) => (d == null ? "—" : DECISION_LABEL[d] || d);
const clauseTypeText = (t) => (t == null ? "Cláusula geral" : CLAUSE_TYPE_LABEL[t] || t);
const severityText = (s) => (s == null ? "Informativo" : SEVERITY_LABEL[s] || s);
const flagSourceText = (s) => (s == null ? "—" : FLAG_SOURCE_LABEL[s] || s);
const checkText = (c) => {
  if (!c) return "Verificação";
  if (CHECK_LABEL[c]) return CHECK_LABEL[c];
  const clean = String(c).replace(/_/g, " ").trim();
  return clean.charAt(0).toUpperCase() + clean.slice(1);
};

function actionText(action) {
  if (!action) return "—";
  if (ACTION_LABEL[action]) return ACTION_LABEL[action];
  if (action.startsWith("human_decision:")) {
    const rawDec = action.slice("human_decision:".length);
    return `Decisão humana: ${decisionText(rawDec)}`;
  }
  return action.replace(/_/g, " ");
}

function formatDateTime(value) {
  if (value == null || value === "") return "—";
  const d = value instanceof Date ? value : new Date(value);
  return Number.isNaN(d.getTime()) ? String(value) : DATE_FMT.format(d);
}

const formatInt = (n) => (n == null ? "—" : INT_FMT.format(n));
const pct = (x) => (x == null ? "—" : `${Math.round(x * 100)}%`);
const shortId = (id) => (!id ? "—" : id.length > 10 ? `${id.slice(0, 8)}…` : id);

function truncate(text, n) {
  if (!text) return "";
  return text.length > n ? `${text.slice(0, n).trim()}…` : text;
}

// Light display sanitization so isolated raw API tokens inside model prose
// never leak in English (does not mutate stored data).
function sanitizeProse(text) {
  if (!text) return "—";
  return String(text)
    .replace(
      /\b(veredito|veredicto|verdict|resultado|status)\s*:\s*`?(compatible|incompatible|insufficient_information|awaiting_review|running|pending|decided)`?/gi,
      (_, label, token) => {
        const key = token.toLowerCase();
        const translated = VERDICT_LABEL[key] || STATUS_LABEL[key] || token;
        const cleanLabel = label.toLowerCase() === "verdict" ? "Veredito" : label;
        return `${cleanLabel}: ${translated}`;
      },
    )
    .replace(/`?\binsufficient_information\b`?/gi, "Informação insuficiente")
    .replace(/`?\bawaiting_review\b`?/gi, "Aguardando revisão");
}

// Clean automated-test phrasing ("Esperado: ...") from example card descriptions
function cleanExampleNote(note) {
  if (!note) return "";
  let s = String(note).trim();
  s = s.replace(
    /\.\s*Esperado:\s*(?:compatível|incompatível|informação insuficiente),\s*/gi,
    ", ",
  );
  s = s.replace(
    /\.\s*Esperado:\s*(?:compatível|incompatível|informação insuficiente)\s*(?:—|–|-)\s*/gi,
    " — ",
  );
  s = s.replace(
    /\s*Esperado:\s*(?:compatível|incompatível|informação insuficiente)[^.]*\.?\s*$/gi,
    "",
  );
  s = s.trim();
  if (s && !/[.!?]$/.test(s)) s += ".";
  return s;
}

// ---------------------------------------------------------------------------
// Clause reference slug formatting & interactive prose chips (Move 3)
// ---------------------------------------------------------------------------
const CLAUSE_SLUG_RE = /^\d+:[a-z0-9._-]*[a-z/][a-z0-9._/-]*$/i;

function formatClauseChipLabel(clauseId) {
  if (!clauseId) return "§";
  const withoutDoc = String(clauseId).replace(/^\d+:/, "");
  const parts = withoutDoc.split("/").filter(Boolean);
  const last = parts[parts.length - 1] || withoutDoc;

  // Purely numeric or dotted section numbers (e.g. "13.3", "1.1.2", "1", "4.2.a")
  if (/^\d+(?:\.[a-z0-9]+)*$/i.test(last)) {
    return `§ ${last}`;
  }
  // Slug starting with a clause number followed by words (e.g. "13-procedimentos-em-caso-de-sinistro")
  const leadingNum = last.match(/^(\d+(?:\.\d+)*)-/);
  if (leadingNum) {
    return `§ ${leadingNum[1]}`;
  }
  // Named section (e.g. "glossario")
  const readable = last.replace(/[-_]+/g, " ").trim();
  return `§ ${readable.length > 16 ? `${readable.slice(0, 15)}…` : readable}`;
}

function isClauseToken(token, knownIds) {
  if (!token) return false;
  if (knownIds && knownIds.has(token)) return true;
  return CLAUSE_SLUG_RE.test(token);
}

// Converts raw clause slugs inside model prose (e.g. [21:13-procedimentos/13.3],
// [18:9/12.3, 18:10/10.1], `1:clausulas/1.1.2`, or bare slugs) into interactive
// clickable `§ ...` buttons without touching innerHTML.
function renderProseWithClauseChips(text, { citations = [], ctxById = {}, onSelectClause } = {}) {
  const clean = sanitizeProse(text);
  if (clean === "—") return [clean];

  const knownIds = new Set((citations || []).map((c) => c.clause_id));
  // Matches: [id] or [id1, id2], `id`, or bare doc:slug/path
  const tokenPattern =
    /\[([^\[\]]+)\]|`([^`\s]+)`|\b(\d+:[a-z0-9._-]*[a-z/][a-z0-9._/-]*)/gi;

  const nodes = [];
  let lastIndex = 0;

  function makeChip(rawId) {
    const ctx = ctxById[rawId];
    const tooltip = ctx && ctx.title ? `${rawId} — ${ctx.title}` : rawId;
    return h(
      "button",
      {
        type: "button",
        class: "clause-ref-chip",
        title: tooltip,
        "aria-label": `Ir para citação ${rawId}`,
        onclick: () => {
          if (onSelectClause) onSelectClause(rawId);
        },
      },
      formatClauseChipLabel(rawId),
    );
  }

  let match;
  while ((match = tokenPattern.exec(clean)) !== null) {
    const fullMatch = match[0];
    const bracketInner = match[1];
    const backtickInner = match[2];
    const bareMatch = match[3];

    let matchedIds = null;
    let trailingPunct = "";

    if (bracketInner != null) {
      const candidates = bracketInner
        .split(/[,;]/)
        .map((s) => s.trim().replace(/^`|`$/g, ""))
        .filter(Boolean);
      if (candidates.length && candidates.every((c) => isClauseToken(c, knownIds))) {
        matchedIds = candidates;
      }
    } else if (backtickInner != null) {
      if (isClauseToken(backtickInner, knownIds)) {
        matchedIds = [backtickInner];
      }
    } else if (bareMatch != null) {
      // Preserve sentence-ending punctuation that may trail a bare slug
      const trimmed = bareMatch.replace(/[.,;:!?)]+$/, "");
      trailingPunct = bareMatch.slice(trimmed.length);
      if (isClauseToken(trimmed, knownIds)) {
        matchedIds = [trimmed];
      }
    }

    if (!matchedIds) continue;

    if (match.index > lastIndex) {
      nodes.push(clean.slice(lastIndex, match.index));
    }
    matchedIds.forEach((cid, idx) => {
      if (idx > 0) nodes.push(" ");
      nodes.push(makeChip(cid));
    });
    if (trailingPunct) nodes.push(trailingPunct);

    lastIndex = match.index + fullMatch.length;
  }

  if (lastIndex < clean.length) {
    nodes.push(clean.slice(lastIndex));
  }

  return nodes.length ? nodes : [clean];
}

// ---------------------------------------------------------------------------
// Safe JSON syntax highlighter for dark code blocks (no innerHTML)
// ---------------------------------------------------------------------------
function renderHighlightedJson(jsonText) {
  const pre = h("pre", { class: "audit-payload-pre", lang: "pt-BR" });
  const tokenRe =
    /("(?:\\u[a-fA-F0-9]{4}|\\[^u]|[^\\"])*"(?:\s*:)?|\b(?:true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)/g;

  let last = 0;
  let m;
  while ((m = tokenRe.exec(jsonText)) !== null) {
    if (m.index > last) pre.append(jsonText.slice(last, m.index));
    const tok = m[0];
    let cls = "json-num";
    if (tok.startsWith('"')) {
      cls = tok.endsWith(":") ? "json-key" : "json-str";
    } else if (tok === "true" || tok === "false") {
      cls = "json-bool";
    } else if (tok === "null") {
      cls = "json-null";
    }
    pre.append(h("span", { class: cls }, tok));
    last = m.index + tok.length;
  }
  if (last < jsonText.length) pre.append(jsonText.slice(last));
  return pre;
}

function darkJsonBlock({ label, jsonText, onClose }) {
  return h(
    "div",
    { class: "code-block-dark" },
    h(
      "div",
      { class: "code-block-head" },
      h("span", {}, label || "Payload JSON"),
      h(
        "div",
        { class: "code-block-actions" },
        h(
          "button",
          {
            type: "button",
            class: "code-dark-btn",
            onclick: () => copyText(jsonText, "JSON copiado"),
          },
          iconCopy(12),
          "Copiar",
        ),
        onClose
          ? h(
              "button",
              { type: "button", class: "code-dark-btn", onclick: onClose },
              "Fechar",
            )
          : null,
      ),
    ),
    renderHighlightedJson(jsonText),
  );
}

function copyableId(id) {
  return h(
    "span",
    { class: "id-chip", title: id },
    h("span", {}, shortId(id)),
    h(
      "button",
      {
        type: "button",
        class: "copy-btn",
        title: `Copiar ID completo (${id})`,
        "aria-label": "Copiar ID completo",
        onclick: (e) => {
          e.preventDefault();
          e.stopPropagation();
          copyText(id, "ID da avaliação copiado");
        },
      },
      iconCopy(13),
    ),
  );
}

// ---------------------------------------------------------------------------
// Modal (Full Clause text & optional JSON inspection)
// ---------------------------------------------------------------------------
function openModal({ title, subtitle, text, isJson = false }) {
  $("#modal-title").textContent = title || "Detalhes";
  const subEl = $("#modal-subtitle");
  if (subtitle) {
    subEl.textContent = subtitle;
    subEl.hidden = false;
  } else {
    subEl.textContent = "";
    subEl.hidden = true;
  }

  const bodyEl = $("#modal-body");
  if (isJson) {
    bodyEl.replaceChildren(
      darkJsonBlock({
        label: "Payload JSON registrado no Audit Trail",
        jsonText: text || "{}",
      }),
    );
  } else {
    bodyEl.textContent = text || "(vazio)";
  }
  $("#modal-backdrop").hidden = false;
}

function closeModal() {
  $("#modal-backdrop").hidden = true;
}

function setupModal() {
  const backdrop = $("#modal-backdrop");
  $("#modal-close").addEventListener("click", closeModal);
  backdrop.addEventListener("click", (e) => {
    if (e.target === backdrop) closeModal();
  });
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeModal();
  });
}
setupModal();

// ---------------------------------------------------------------------------
// Shared UI building blocks
// ---------------------------------------------------------------------------
function breadcrumb(items) {
  const nav = h("nav", { class: "breadcrumb", "aria-label": "Navegação estrutural" });
  items.forEach((item, idx) => {
    if (idx > 0) nav.append(h("span", { class: "breadcrumb-sep", "aria-hidden": "true" }, "/"));
    if (item.href) {
      nav.append(h("a", { href: item.href }, item.label));
    } else {
      nav.append(h("span", { class: "breadcrumb-current" }, item.label));
    }
  });
  return nav;
}

function banner(kind, msg, onRetry) {
  return h(
    "div",
    { class: `banner banner--${kind}` },
    msg,
    onRetry ? " " : null,
    onRetry
      ? h(
          "a",
          {
            href: "#",
            style: "font-weight:500;margin-left:6px;text-decoration:underline",
            onclick: (e) => {
              e.preventDefault();
              onRetry();
            },
          },
          "Tentar novamente",
        )
      : null,
  );
}

function updateNavActive(activeKey) {
  document.querySelectorAll(".topnav a[data-nav]").forEach((a) => {
    const match = a.dataset.nav === activeKey;
    a.classList.toggle("is-active", match);
    if (match) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
}

// ---------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------
const view = () => $("#view");
let teardown = null;

function render(node) {
  if (teardown) {
    teardown();
    teardown = null;
  }
  view().replaceChildren(node);
}

async function route() {
  const hash = location.hash || "#/";
  const m = hash.match(/^#\/a\/([^/]+)/);
  try {
    if (m) {
      updateNavActive("history");
      await viewAssessment(decodeURIComponent(m[1]));
    } else if (hash.startsWith("#/history")) {
      updateNavActive("history");
      await viewHistory();
    } else {
      updateNavActive("intake");
      await viewIntake();
    }
  } catch (err) {
    render(h("div", {}, banner("error", errText(err), route)));
  }
}

window.addEventListener("hashchange", route);
window.addEventListener("DOMContentLoaded", route);

// ===========================================================================
// VIEW 1: Home / Nova avaliação
// Full-width page header + architecture telemetry strip -> aligned 2-col grid
// ===========================================================================
async function viewIntake() {
  const wrap = h("div", {});
  render(wrap);

  // Full-width header so form card and examples panel align horizontally
  const pageHeader = h(
    "div",
    { class: "page-header" },
    h("h1", {}, "Avaliar um sinistro"),
    h(
      "p",
      { class: "page-subtitle" },
      "Insira o relato do segurado e o processo SUSEP para analisar a compatibilidade com as condições gerais, ou selecione um exemplo pronto ao lado.",
    ),
    h(
      "div",
      {
        class: "arch-telemetry",
        role: "note",
        "aria-label": "Especificações técnicas do pipeline",
      },
      h("span", { class: "arch-dot", "aria-hidden": "true" }),
      h("span", {}, "Corpus SUSEP"),
      h("span", { class: "arch-sep", "aria-hidden": "true" }, "·"),
      h("span", {}, "30 produtos"),
      h("span", { class: "arch-sep", "aria-hidden": "true" }, "·"),
      h("span", {}, "4.540 chunks"),
      h("span", { class: "arch-sep", "aria-hidden": "true" }, "·"),
      h("span", {}, "Hybrid RAG + Reranker"),
      h("span", { class: "arch-sep", "aria-hidden": "true" }, "·"),
      h("span", {}, "LangGraph HITL"),
    ),
  );

  const formCard = h(
    "form",
    {
      class: "card",
      onsubmit: (e) => {
        e.preventDefault();
        submit();
      },
    },
    h(
      "div",
      { class: "field" },
      h("label", { for: "raw" }, "Relato do sinistro"),
      h("textarea", {
        id: "raw",
        lang: "pt-BR",
        rows: "8",
        required: "required",
        placeholder:
          "Descreva o ocorrido com data aproximada, circunstâncias do evento e danos verificados…",
      }),
    ),
    h(
      "div",
      { class: "form-row-2" },
      h(
        "div",
        { class: "field" },
        h("label", { for: "policy" }, "Processo SUSEP"),
        h("input", {
          id: "policy",
          type: "text",
          class: "input-mono",
          required: "required",
          placeholder: "15414.610650/2024-59",
        }),
        h("div", { class: "field-hint" }, "Produto registrado ao qual o sinistro está vinculado."),
      ),
      h(
        "div",
        { class: "field" },
        h("label", { for: "cid" }, "ID do sinistro (opcional)"),
        h("input", {
          id: "cid",
          type: "text",
          class: "input-mono",
          placeholder: "Gerado automaticamente",
        }),
        h("div", { class: "field-hint" }, "Identificador interno para localizar no histórico."),
      ),
    ),
    h(
      "div",
      { class: "intake-form-footer" },
      h("button", { type: "submit", class: "btn btn--primary" }, "Executar avaliação"),
      h("span", { class: "intake-eta" }, "Pipeline típico: 1–4 min"),
    ),
    h("div", { id: "form-msg", style: "margin-top:14px" }),
  );

  const exampleList = h(
    "div",
    { class: "example-list" },
    h(
      "div",
      { class: "loading-state", style: "padding:18px 20px" },
      h("span", { class: "spinner" }),
      "Carregando exemplos…",
    ),
  );

  const rightCol = h(
    "aside",
    { class: "examples-panel", "aria-label": "Exemplos prontos" },
    h(
      "div",
      { class: "examples-head" },
      h("h2", {}, "Exemplos prontos"),
      h(
        "p",
        {},
        "Clique em um sinistro sintético para preencher o formulário ao lado e executar a análise.",
      ),
    ),
    exampleList,
  );

  wrap.append(pageHeader, h("div", { class: "intake-grid" }, formCard, rightCol));

  let selectedExampleEl = null;

  try {
    const examples = await apiFetch("/demo/api/examples");
    exampleList.replaceChildren(...examples.map((ex) => exampleItem(ex)));
  } catch (err) {
    exampleList.replaceChildren(
      h(
        "div",
        { style: "padding:16px 20px" },
        banner("warn", `Não foi possível carregar os exemplos — ${errText(err)}`),
      ),
    );
  }

  function exampleItem(ex) {
    const verdict = ex.expected_verdict || "insufficient_information";
    const item = h(
      "button",
      {
        type: "button",
        class: "example-item",
        onclick: () => {
          $("#raw").value = ex.raw_text;
          $("#policy").value = ex.policy_ref || "";
          $("#cid").value = ex.claim_id || "";
          $("#form-msg").replaceChildren();

          if (selectedExampleEl) selectedExampleEl.classList.remove("is-selected");
          item.classList.add("is-selected");
          selectedExampleEl = item;

          formCard.classList.remove("card--flash");
          void formCard.offsetWidth;
          formCard.classList.add("card--flash");

          toast("Exemplo preenchido no formulário");
          const submitBtn = formCard.querySelector("button[type=submit]");
          if (submitBtn) submitBtn.focus({ preventScroll: true });
          if (window.innerWidth <= 960) {
            formCard.scrollIntoView({ behavior: "smooth", block: "start" });
          }
        },
      },
      h(
        "div",
        { class: "example-item-top" },
        h("span", { class: "example-item-title" }, ex.label),
        h("span", { class: `pill pill--${verdict}` }, verdictText(verdict)),
      ),
      h("p", { class: "example-item-desc" }, cleanExampleNote(ex.note)),
    );
    return item;
  }

  async function submit() {
    const raw = $("#raw").value.trim();
    const policy = $("#policy").value.trim();
    const cid = $("#cid").value.trim();
    const msg = $("#form-msg");
    msg.replaceChildren();
    if (!raw) {
      msg.append(banner("error", "O relato do sinistro é obrigatório."));
      return;
    }
    if (!policy) {
      msg.append(banner("error", "O número do processo SUSEP é obrigatório."));
      return;
    }

    const btn = formCard.querySelector("button[type=submit]");
    btn.disabled = true;
    btn.textContent = "Enviando…";
    try {
      const body = { raw_text: raw, policy_ref: policy };
      if (cid) body.claim_id = cid;
      const res = await apiFetch("/v1/assessments", {
        method: "POST",
        body: JSON.stringify(body),
      });
      upsertRecent({
        assessment_id: res.assessment_id,
        claim_id: cid || "(gerado)",
        status: res.status || "pending",
        policy_ref: policy,
        raw_preview: truncate(raw, 280),
        at: Date.now(),
      });
      location.hash = `#/a/${encodeURIComponent(res.assessment_id)}`;
    } catch (err) {
      btn.disabled = false;
      btn.textContent = "Executar avaliação";
      msg.append(banner("error", errText(err)));
    }
  }
}

// ===========================================================================
// VIEW 2: Assessment lifecycle (progress / failed / awaiting_review / decided)
// ===========================================================================
async function viewAssessment(id) {
  const root = h("div", {});
  render(root);
  root.append(
    breadcrumb([{ label: "← Voltar ao histórico", href: "#/history" }, { label: shortId(id) }]),
    h("div", { class: "loading-state" }, h("span", { class: "spinner" }), "Carregando avaliação…"),
  );

  let stopped = false;
  let progressAvailable = true;
  const startedAt = Date.now();
  let progress = null;

  teardown = () => {
    stopped = true;
  };

  async function tick() {
    if (stopped) return;
    let a;
    try {
      a = await apiFetch(`/v1/assessments/${encodeURIComponent(id)}`);
    } catch (err) {
      if (err.status === 404) {
        root.replaceChildren(
          breadcrumb([
            { label: "← Voltar ao histórico", href: "#/history" },
            { label: shortId(id) },
          ]),
          banner("error", "Nenhuma avaliação encontrada com este identificador."),
        );
        return;
      }
      root.replaceChildren(
        breadcrumb([{ label: "← Voltar ao histórico", href: "#/history" }, { label: shortId(id) }]),
        banner("error", errText(err), () => route()),
      );
      scheduleNext();
      return;
    }

    upsertRecent({
      assessment_id: id,
      claim_id: a.claim_id,
      status: a.status,
      verdict: a.verdict,
      policy_ref: a.citations?.[0]?.susep_process || undefined,
    });

    if (a.status === "pending" || a.status === "running") {
      if (progressAvailable) {
        try {
          const p = await apiFetch(`/demo/api/assessments/${encodeURIComponent(id)}/progress`);
          progress = p;
          if (!p.available) progressAvailable = false;
        } catch {
          progressAvailable = false;
        }
      }
      renderProgress(root, id, a, progress, startedAt);
      scheduleNext();
    } else if (a.status === "failed") {
      renderFailed(root, id, a);
    } else if (a.status === "awaiting_review" || a.status === "decided") {
      await renderAssessmentDetail(root, id, a);
    }
  }

  function scheduleNext() {
    if (stopped) return;
    const wait = Date.now() - startedAt > MAX_WAIT_MS ? POLL_MS * 4 : POLL_MS;
    setTimeout(tick, wait);
  }

  tick();
}

// Compute live state for every node in the faithful LangGraph topology (Move 2)
function computeTopologyStates(a, progress) {
  const seen = (progress && progress.nodes_seen) || [];
  const next = (progress && progress.next_nodes) || [];
  const hasAny = (list, nodes) => nodes.some((n) => list.includes(n));
  const atReview = a.status === "awaiting_review";

  if (!progress || !progress.available || !progress.started) {
    return {
      intake: a.status === "running" ? "active" : "pending",
      clarification: "pending",
      retrieval: "pending",
      compatibility: "pending",
      consistency: "pending",
      injection_scan: "pending",
      recommendation: "pending",
      review: "pending",
    };
  }

  const passedClarification = hasAny(seen, POST_CLARIFICATION_NODES) || hasAny(next, POST_CLARIFICATION_NODES);
  const passedRetrieval = hasAny(seen, POST_RETRIEVAL_NODES) || hasAny(next, POST_RETRIEVAL_NODES);
  const passedParallel = hasAny(seen, POST_PARALLEL_NODES) || hasAny(next, POST_PARALLEL_NODES);

  const intake =
    atReview || seen.includes("intake") || passedClarification
      ? "done"
      : next.includes("intake")
        ? "active"
        : "pending";

  let clarification = "pending";
  if (hasAny(next, ["clarification", "clarification_exhausted"])) {
    clarification = "active";
  } else if (hasAny(seen, ["clarification", "clarification_exhausted"])) {
    clarification = "done";
  } else if (passedClarification || atReview) {
    clarification = "skipped";
  }

  const retrieval = seen.includes("retrieval")
    ? "done"
    : next.includes("retrieval")
      ? "active"
      : passedRetrieval || atReview
        ? "skipped"
        : "pending";

  const compatibility = seen.includes("compatibility")
    ? "done"
    : next.includes("compatibility")
      ? "active"
      : passedParallel || atReview
        ? "skipped"
        : "pending";

  const consistency = seen.includes("consistency")
    ? "done"
    : next.includes("consistency")
      ? "active"
      : passedParallel || atReview
        ? "skipped"
        : "pending";

  const injection_scan = seen.includes("injection_scan")
    ? "done"
    : next.includes("injection_scan")
      ? "active"
      : passedParallel || atReview
        ? "skipped"
        : "pending";

  const recommendation =
    atReview || seen.includes("recommendation") || seen.includes("human_review") || next.includes("human_review")
      ? "done"
      : next.includes("recommendation")
        ? "active"
        : "pending";

  const review = seen.includes("human_review")
    ? "done"
    : atReview || next.includes("human_review")
      ? "active"
      : "pending";

  return {
    intake,
    clarification,
    retrieval,
    compatibility,
    consistency,
    injection_scan,
    recommendation,
    review,
  };
}

function activeStageDescription(a, progress, states) {
  if (progress && !progress.available) {
    return "Acompanhamento detalhado do checkpoint indisponível — aguardando conclusão da análise.";
  }
  if (!progress || !progress.started) {
    return a.status === "pending"
      ? "Na fila — aguardando o worker iniciar o pipeline no LangGraph…"
      : "Extraindo entidades do relato e verificando informações essenciais…";
  }
  if (states.intake === "active") {
    return "Extraindo entidades do relato e verificando informações essenciais…";
  }
  if (states.clarification === "active") {
    return "Informações pendentes detectadas — executando ciclo de esclarecimento…";
  }
  if (states.retrieval === "active") {
    return "Executando Hybrid RAG (BM25 + vetorial) e reranking de cláusulas na base SUSEP…";
  }
  if (states.compatibility === "active" && states.consistency === "active") {
    return "Executando fan-out paralelo: compatibilidade contratual e consistência narrativa…";
  }
  if (states.compatibility === "active") {
    return states.consistency === "done"
      ? "Concluindo análise de compatibilidade com as cláusulas recuperadas (consistência finalizada)…"
      : "Avaliando compatibilidade do relato frente às cláusulas recuperadas…";
  }
  if (states.consistency === "active") {
    return states.compatibility === "done"
      ? "Concluindo checks de consistência (compatibilidade finalizada)…"
      : "Executando checks determinísticos e semânticos de consistência…";
  }
  if (states.injection_scan === "active") {
    return "Executando prompt injection scan nas cláusulas e no relato…";
  }
  if (states.recommendation === "active") {
    return "Consolidando parecer com grounding em cláusulas, citações e nível de confiança…";
  }
  if (states.review === "active") {
    return "Preparando checkpoint HITL para revisão do analista…";
  }
  return "Executando pipeline de análise contratual…";
}

function renderNodeCircle(state, small = false) {
  const iconSize = small ? 11 : 13;
  const content =
    state === "done"
      ? iconCheck(iconSize)
      : state === "skipped"
        ? iconSkip(11)
        : state === "active"
          ? h("span", { class: small ? "step-dot step-dot--sm" : "step-dot" })
          : null;
  return h(
    "div",
    { class: small ? "step-node step-node--sm" : "step-node", "aria-hidden": "true" },
    content,
  );
}

function edgeState(toState) {
  if (toState === "done" || toState === "skipped") return "done";
  if (toState === "active") return "active";
  return "";
}

function renderProgress(root, id, a, progress, startedAt) {
  const elapsed = Math.round((Date.now() - startedAt) / 1000);
  const over = Date.now() - startedAt > MAX_WAIT_MS;
  const local = getRecent(id);
  const st = computeTopologyStates(a, progress);

  const parallelAnyActive =
    st.compatibility === "active" ||
    st.consistency === "active" ||
    st.injection_scan === "active";
  const parallelAllDone = st.compatibility === "done" && st.consistency === "done";
  const parallelGroupState = parallelAnyActive
    ? "active"
    : parallelAllDone
      ? "done"
      : "";

  const linearStep = (label, state) =>
    h(
      "div",
      { class: `dag-step step--${state}` },
      renderNodeCircle(state, false),
      h("span", { class: "step-label" }, label),
      state === "skipped" ? h("span", { class: "step-sub" }, "Pulado") : null,
    );

  const edgeEl = (toState) => {
    const cls = edgeState(toState);
    return h("div", {
      class: `dag-edge${cls ? ` dag-edge--${cls}` : ""}`,
      "aria-hidden": "true",
    });
  };

  const parallelFanOut = h(
    "div",
    { class: "dag-fanout-wrap", "aria-label": "Fan-out paralelo: Compatibilidade e Consistência" },
    svgForkIn(parallelGroupState),
    h(
      "div",
      {
        class: `dag-parallel-box${parallelGroupState ? ` dag-parallel-box--${parallelGroupState}` : ""}`,
      },
      h("span", { class: "dag-parallel-tag" }, "FAN-OUT"),
      h(
        "div",
        { class: `dag-branch step--${st.compatibility}` },
        renderNodeCircle(st.compatibility, true),
        h("span", { class: "step-label" }, "Compatibilidade"),
      ),
      h(
        "div",
        { class: `dag-branch step--${st.consistency}` },
        renderNodeCircle(st.consistency, true),
        h("span", { class: "step-label" }, "Consistência"),
      ),
    ),
    svgForkOut(edgeState(st.recommendation)),
  );

  const dag = h(
    "div",
    { class: "pipeline-dag", role: "group", "aria-label": "Progresso do pipeline de avaliação" },
    linearStep("Intake", st.intake),
    edgeEl(st.clarification),
    linearStep("Esclarecimento", st.clarification),
    edgeEl(st.retrieval),
    linearStep("Retrieval", st.retrieval),
    edgeEl(parallelGroupState || "pending"),
    parallelFanOut,
    edgeEl(st.recommendation),
    linearStep("Recomendação", st.recommendation),
    edgeEl(st.review),
    linearStep("Checkpoint HITL", st.review),
  );

  const stageDesc = h(
    "div",
    { class: "progress-stage-note" },
    h("span", { class: "live-dot", "aria-hidden": "true" }),
    h("span", {}, activeStageDescription(a, progress, st)),
  );

  const mainCard = h(
    "div",
    { class: "card" },
    h(
      "div",
      { class: "row-between" },
      h(
        "div",
        {},
        h("h2", {}, "Avaliando sinistro…"),
        h(
          "div",
          { class: "progress-meta" },
          h("span", { class: "mono-med", style: "color:var(--ink-primary)" }, a.claim_id),
          h("span", { class: `pill pill--${a.status}` }, statusText(a.status)),
          copyableId(id),
        ),
      ),
      h(
        "span",
        { class: "elapsed" },
        h("span", { class: "spinner" }),
        `${elapsed}s decorridos`,
      ),
    ),
    dag,
    stageDesc,
    over
      ? h(
          "div",
          { style: "margin-top:14px" },
          banner(
            "warn",
            "Esta execução já passa de cinco minutos. O acompanhamento continua em intervalos maiores até a conclusão.",
          ),
        )
      : null,
  );

  // Secondary context card below the stepper so the screen has meaningful context
  const contextItems = [];
  if (local && local.policy_ref) {
    contextItems.push(
      h(
        "div",
        { class: "row", style: "gap:8px;font-size:13px" },
        h("span", { class: "faint" }, "Processo SUSEP:"),
        h("span", { class: "mono-med", style: "color:var(--ink-primary)" }, local.policy_ref),
      ),
    );
  }
  if (local && local.raw_preview) {
    contextItems.push(h("p", { class: "progress-excerpt", lang: "pt-BR" }, local.raw_preview));
  }
  const contextCard = contextItems.length
    ? h(
        "div",
        { class: "card card--subtle progress-context" },
        h("div", { class: "card-title-sm" }, "Contexto submetido"),
        ...contextItems,
      )
    : h(
        "div",
        { class: "card card--subtle progress-context" },
        h("div", { class: "card-title-sm" }, "Andamento"),
        h(
          "p",
          { class: "muted", style: "margin:0;font-size:13px" },
          "O pipeline extrai entidades do relato, faz retrieval das cláusulas na base SUSEP, avalia compatibilidade e consistência em fan-out paralelo e consolida o parecer para o checkpoint HITL.",
        ),
      );

  root.replaceChildren(
    breadcrumb([
      { label: "Histórico", href: "#/history" },
      { label: a.claim_id || shortId(id) },
    ]),
    h("div", { class: "progress-wrap" }, mainCard, contextCard),
  );
}

function renderFailed(root, id, a) {
  root.replaceChildren(
    breadcrumb([
      { label: "Histórico", href: "#/history" },
      { label: a.claim_id || shortId(id) },
    ]),
    h(
      "div",
      { class: "progress-wrap" },
      h(
        "div",
        { class: "card" },
        h(
          "div",
          { class: "card-header" },
          h("h2", {}, "Falha na execução"),
          h("span", { class: "pill pill--failed" }, statusText("failed")),
        ),
        h(
          "div",
          { class: "progress-meta", style: "margin-bottom:14px" },
          h("span", { class: "mono-med", style: "color:var(--ink-primary)" }, a.claim_id),
          copyableId(id),
          h("span", { class: "mono" }, formatDateTime(a.created_at)),
        ),
        banner("error", a.error || "Nenhuma causa detalhada foi registrada."),
        h(
          "p",
          { class: "muted", style: "font-size:13px" },
          "Falhas pontuais podem ocorrer quando o modelo rápido retorna uma saída estruturada vazia na etapa de Intake. Executar novamente costuma concluir normalmente.",
        ),
        h(
          "div",
          { class: "btn-row" },
          h("a", { class: "btn btn--primary btn--sm", href: "#/" }, "Nova avaliação"),
          h("a", { class: "btn btn--sm", href: "#/history" }, "Voltar ao histórico"),
        ),
      ),
    ),
  );
}

// ===========================================================================
// Assessment Detail & Decision (awaiting_review & decided — 2-column sticky)
// ===========================================================================
async function renderAssessmentDetail(root, id, a) {
  const ctxById = await clauseContext(a.citations);
  const local = getRecent(id);
  const susepProcess =
    a.citations?.[0]?.susep_process ||
    Object.values(ctxById)[0]?.susep_process ||
    local?.policy_ref ||
    null;

  // Build citations first so prose chips can jump directly to citation cards
  const { card: citationsSection, elementMap: citationElements } = citationsCard(
    a.citations,
    ctxById,
  );

  function scrollToCitation(clauseId) {
    let target = citationElements.get(clauseId);
    if (!target) {
      // Fallback: match by suffix if a slightly abbreviated slug was emitted
      for (const [key, el] of citationElements.entries()) {
        if (key.endsWith(clauseId) || clauseId.endsWith(key)) {
          target = el;
          break;
        }
      }
    }
    if (!target) {
      toast(`Cláusula ${formatClauseChipLabel(clauseId)} não encontrada nas citações.`);
      return;
    }
    target.scrollIntoView({ behavior: "smooth", block: "center" });
    target.classList.remove("citation--highlight");
    void target.offsetWidth;
    target.classList.add("citation--highlight");
  }

  const proseChipOpts = {
    citations: a.citations || [],
    ctxById,
    onSelectClause: scrollToCitation,
  };

  // --- Left Column (~65%): Analysis, Evidence & Collapsible Audit ----------
  const leftCol = h("div", { class: "detail-main" });

  // 1. Missing information (if any)
  if (a.missing_information && a.missing_information.length) {
    leftCol.append(
      h(
        "div",
        { class: "card" },
        h("h3", { style: "margin-bottom:10px" }, "Informações pendentes"),
        h(
          "div",
          { class: "row" },
          ...a.missing_information.map((t) => h("span", { class: "chip" }, MISSING_LABEL[t] || t)),
        ),
        a.clarification_exhausted
          ? h(
              "p",
              { class: "muted", style: "margin:12px 0 0;font-size:13px" },
              "O ciclo de esclarecimento solicitou estas informações sem retorno — a análise foi encerrada como informação insuficiente.",
            )
          : null,
      ),
    );
  }

  // 2. Parecer card (Justificativa with interactive § chips + Ação recomendada)
  leftCol.append(
    h(
      "div",
      { class: "card" },
      h("div", { class: "card-title-sm" }, "Parecer do sistema"),
      h("h3", { style: "margin-bottom:8px" }, "Justificativa"),
      h(
        "p",
        { class: "prose", lang: "pt-BR" },
        ...renderProseWithClauseChips(a.reasoning, proseChipOpts),
      ),
      h("div", { class: "hr" }),
      h("h3", { style: "margin-bottom:8px" }, "Ação recomendada"),
      h(
        "p",
        { class: "prose", lang: "pt-BR" },
        ...renderProseWithClauseChips(a.recommended_action, proseChipOpts),
      ),
    ),
  );

  // 3. Analyst revision (only when decided with an edited assessment)
  if (a.status === "decided" && a.decision && a.decision.edited_assessment) {
    const ed = a.decision.edited_assessment;
    leftCol.append(
      h(
        "div",
        { class: "card revision-card" },
        h(
          "div",
          { class: "card-header" },
          h("h3", {}, "Parecer revisado pelo analista"),
          h(
            "div",
            { class: "row", style: "gap:8px" },
            h("span", { class: `pill pill--${ed.verdict}` }, verdictText(ed.verdict)),
            h("span", { class: "mono faint", style: "font-size:12px" }, `Confiança ${pct(ed.confidence)}`),
          ),
        ),
        h(
          "p",
          { class: "prose", lang: "pt-BR" },
          ...renderProseWithClauseChips(ed.reasoning, proseChipOpts),
        ),
        ed.recommended_action
          ? h(
              "div",
              {},
              h("div", { class: "hr" }),
              h("div", { class: "card-title-sm" }, "Ação recomendada (revisada)"),
              h(
                "p",
                { class: "prose", lang: "pt-BR" },
                ...renderProseWithClauseChips(ed.recommended_action, proseChipOpts),
              ),
            )
          : null,
      ),
    );
  }

  // 4. Consistency flags (if any)
  if (a.consistency_flags && a.consistency_flags.length) {
    leftCol.append(
      h(
        "div",
        { class: "card" },
        h("h3", { style: "margin-bottom:12px" }, `Alertas de consistência (${a.consistency_flags.length})`),
        h(
          "div",
          { class: "stack" },
          ...a.consistency_flags.map((f) =>
            h(
              "div",
              { class: "flag-item" },
              h(
                "div",
                { class: "flag-head" },
                h("span", { class: `pill pill--${f.severity}` }, severityText(f.severity)),
                h("span", { class: "flag-title" }, checkText(f.check)),
                h("span", { class: "pill pill--ghost" }, flagSourceText(f.source)),
              ),
              h("p", { class: "flag-detail", lang: "pt-BR" }, sanitizeProse(f.detail)),
            ),
          ),
        ),
      ),
    );
  }

  // 5. Citations (grouped document header + clean cards)
  leftCol.append(citationsSection);

  // 6. Collapsible Audit Trail (on decided runs)
  if (a.status === "decided") {
    const auditHost = h("div", {});
    leftCol.append(auditHost);
    loadAuditAccordion(auditHost, id);
  }

  // --- Right Column (~35%, sticky): Verdict Summary & Human Action ---------
  const rightCol = h(
    "aside",
    { class: "detail-rail" },
    verdictSummaryCard(id, a, susepProcess),
    a.status === "awaiting_review" ? checkpointCard(id, a) : decisionSummaryCard(a.decision),
  );

  root.replaceChildren(
    breadcrumb([
      { label: "Histórico", href: "#/history" },
      { label: a.claim_id || shortId(id) },
    ]),
    h("div", { class: "detail-grid" }, leftCol, rightCol),
  );
}

function verdictSummaryCard(id, a, susepProcess) {
  const confPct = Math.round((a.confidence || 0) * 100);
  const verdictKey = a.verdict || "neutral";

  const metaItems = [
    h(
      "div",
      { class: "meta-item" },
      h("span", { class: "meta-key" }, "Sinistro"),
      h("span", { class: "meta-val mono" }, a.claim_id || "—"),
    ),
    h(
      "div",
      { class: "meta-item" },
      h("span", { class: "meta-key" }, "Avaliação"),
      copyableId(id),
    ),
  ];

  if (susepProcess) {
    metaItems.push(
      h(
        "div",
        { class: "meta-item" },
        h("span", { class: "meta-key" }, "Processo SUSEP"),
        h("span", { class: "meta-val mono" }, susepProcess),
      ),
    );
  }

  metaItems.push(
    h(
      "div",
      { class: "meta-item" },
      h("span", { class: "meta-key" }, "Status"),
      h("span", { class: `pill pill--${a.status}` }, statusText(a.status)),
    ),
    h(
      "div",
      { class: "meta-item" },
      h("span", { class: "meta-key" }, "Registrado em"),
      h("span", { class: "meta-val mono" }, formatDateTime(a.created_at)),
    ),
  );

  return h(
    "div",
    { class: "card" },
    h("div", { class: "card-title-sm" }, "Resumo do veredito"),
    h(
      "div",
      { class: "verdict-card-head" },
      h("span", { class: `pill pill--lg pill--${verdictKey}` }, verdictText(a.verdict)),
      h(
        "span",
        { class: `pill pill--${a.is_grounded ? "compatible" : "neutral"}` },
        a.is_grounded ? iconCheck(12) : null,
        a.is_grounded ? "Com grounding" : "Sem grounding",
      ),
    ),
    h(
      "div",
      { class: "meter" },
      h(
        "div",
        { class: "meter-head" },
        h("span", { class: "meter-label" }, "Confiança"),
        h("span", { class: "meter-value" }, `${confPct}%`),
      ),
      h(
        "div",
        { class: "meter-track" },
        h("div", {
          class: `meter-fill meter-fill--${verdictKey}`,
          style: `width:${confPct}%`,
        }),
      ),
    ),
    h("div", { class: "meta-list" }, ...metaItems),
  );
}

// Clean pill with thin horizontal bar (handles 0..1 score & co-retrieval)
function relevanceIndicator(c) {
  if (c.retrieval_source === "exclusion_co_retrieval") {
    return h(
      "span",
      {
        class: "pill pill--clause-exclusion",
        title: "Cláusula de exclusão vinculada por co-retrieval (sem score de rerank)",
      },
      "Exclusão (co-retrieval)",
    );
  }
  if (c.relevance_score == null) {
    return h("span", { class: "relevance-pill" }, "Score —");
  }
  const raw = Number(c.relevance_score);
  const p = Number.isFinite(raw) ? Math.max(0, Math.min(100, Math.round(raw * 100))) : 0;
  return h(
    "span",
    { class: "relevance-pill", title: `Score de relevância: ${p}%` },
    h("span", {}, "Score"),
    h(
      "span",
      { class: "relevance-bar", "aria-hidden": "true" },
      h("span", { class: "relevance-bar-fill", style: `width:${p}%` }),
    ),
    h("span", { class: "relevance-score" }, `${p}%`),
  );
}

function docHeaderDescriptor(c, ctx) {
  if (ctx) {
    return {
      key: `ctx:${ctx.insurer}|${ctx.product_line}|${ctx.susep_process}|${ctx.filing_year}`,
      insurer: ctx.insurer,
      productLine: ctx.product_line,
      susep: ctx.susep_process,
      year: ctx.filing_year,
    };
  }
  return {
    key: `raw:${c.susep_process}|${c.document_id}`,
    insurer: null,
    productLine: null,
    susep: c.susep_process,
    docId: c.document_id,
  };
}

function renderGroupedDocBanner(desc) {
  if (desc.insurer) {
    return h(
      "div",
      { class: "citations-doc-header" },
      h("strong", {}, desc.insurer),
      h("span", { class: "arch-sep", "aria-hidden": "true" }, "·"),
      h("span", {}, desc.productLine),
      h("span", { class: "arch-sep", "aria-hidden": "true" }, "·"),
      h("span", { class: "mono" }, `SUSEP ${desc.susep}`),
      h("span", { class: "arch-sep", "aria-hidden": "true" }, "·"),
      h("span", { class: "mono" }, desc.year),
    );
  }
  return h(
    "div",
    { class: "citations-doc-header" },
    h("span", { class: "mono" }, `SUSEP ${desc.susep}`),
    h("span", { class: "arch-sep", "aria-hidden": "true" }, "·"),
    h("span", { class: "mono" }, `Documento ${desc.docId}`),
  );
}

function citationsCard(citations, ctxById) {
  const list = citations || [];
  const count = list.length;
  const elementMap = new Map();

  const card = h(
    "div",
    { class: "card" },
    h("h3", { style: "margin-bottom:14px" }, `Citações (${count})`),
  );

  if (!count) {
    card.append(
      h(
        "p",
        { class: "muted", style: "margin:0;font-size:13.5px" },
        "Esta avaliação não citou nenhuma cláusula — o sistema absteve-se por falta de contexto suficiente.",
      ),
    );
    return { card, elementMap };
  }

  // Group repeated document metadata when all citations share the same filing
  const descriptors = list.map((c) => docHeaderDescriptor(c, ctxById[c.clause_id]));
  const allSameDoc = descriptors.every((d) => d.key === descriptors[0].key);
  if (allSameDoc) {
    card.append(renderGroupedDocBanner(descriptors[0]));
  }

  const indexMissing = list.some((c) => !ctxById[c.clause_id]);

  for (const c of list) {
    const ctx = ctxById[c.clause_id];
    const pageSpan = ctx
      ? ctx.page_start === ctx.page_end
        ? `p. ${ctx.page_start}`
        : `pp. ${ctx.page_start}–${ctx.page_end}`
      : null;

    const fullText = ctx ? ctx.text : c.excerpt;
    const shortExcerpt = truncate(c.excerpt, 240);
    const modalSubtitle = ctx
      ? `${ctx.insurer} · ${ctx.product_line} · SUSEP ${ctx.susep_process} · ${pageSpan}`
      : `SUSEP ${c.susep_process} · Cláusula ${c.clause_id}`;
    const open = () =>
      openModal({
        title: (ctx && ctx.title) || `Cláusula ${c.clause_id}`,
        subtitle: modalSubtitle,
        text: fullText,
      });

    const clauseTypeKey = CLAUSE_TYPE_LABEL[c.clause_type] ? c.clause_type : "other";
    const sectionTag = formatClauseChipLabel(c.clause_id);

    // Per-card document metadata only shown when citations span multiple documents
    const perCardDocMeta = !allSameDoc
      ? ctx
        ? h(
            "div",
            { class: "citation-meta" },
            h("strong", {}, ctx.insurer),
            ` · ${ctx.product_line} · `,
            h("span", { class: "mono" }, `SUSEP ${ctx.susep_process}`),
            ` · `,
            h("span", { class: "mono" }, ctx.filing_year),
          )
        : h(
            "div",
            { class: "citation-meta" },
            h("span", { class: "mono" }, `SUSEP ${c.susep_process}`),
            ` · documento ${c.document_id}`,
          )
      : null;

    const citationEl = h(
      "div",
      { class: "citation", dataset: { clauseId: c.clause_id } },
      h(
        "div",
        { class: "citation-top" },
        h(
          "div",
          { class: "citation-top-left" },
          h("span", { class: `pill pill--clause-${clauseTypeKey}` }, clauseTypeText(c.clause_type)),
          h("span", { class: "citation-section-tag", title: c.clause_id }, sectionTag),
        ),
        relevanceIndicator(c),
      ),
      perCardDocMeta,
      h(
        "div",
        { class: "citation-clause-row" },
        h(
          "span",
          { class: "citation-clause-title", lang: "pt-BR" },
          (ctx && ctx.title) || `Cláusula ${c.clause_id}`,
        ),
        pageSpan ? h("span", { class: "citation-page" }, pageSpan) : null,
      ),
      h("blockquote", { class: "excerpt", lang: "pt-BR", onclick: open }, shortExcerpt || "—"),
      ctx || c.excerpt
        ? h(
            "button",
            { type: "button", class: "link-btn", onclick: open },
            "Ler cláusula completa →",
          )
        : null,
    );

    if (!elementMap.has(c.clause_id)) {
      elementMap.set(c.clause_id, citationEl);
    }
    card.append(citationEl);
  }

  if (indexMissing) {
    card.append(
      h(
        "p",
        { class: "faint", style: "font-size:12px;margin:12px 0 0" },
        "Texto completo ou página indisponível para algumas citações neste ambiente.",
      ),
    );
  }

  return { card, elementMap };
}

// --- Human Checkpoint (Sticky Right Rail when awaiting_review) ------------
function checkpointCard(id, a) {
  const msg = h("div", { style: "margin-top:12px" });
  const editBox = h("div", { class: "edit-drawer", hidden: true });
  let editBuilt = false;

  const card = h(
    "div",
    { class: "card checkpoint-card" },
    h("h3", {}, "Checkpoint HITL"),
    h(
      "p",
      { class: "checkpoint-sub" },
      "Sua decisão é registrada ao lado do parecer do sistema, sem sobrescrevê-lo.",
    ),
    h(
      "div",
      { class: "field" },
      h("label", { for: "notes" }, "Observações (opcional)"),
      h("textarea", {
        id: "notes",
        rows: "3",
        lang: "pt-BR",
        placeholder: "Registre justificativa ou contexto complementar da sua decisão…",
      }),
    ),
    h(
      "div",
      { class: "checkpoint-actions" },
      h(
        "button",
        { type: "button", class: "btn btn--approve", onclick: () => decide("approve") },
        "Aprovar",
      ),
      h("button", { type: "button", class: "btn", onclick: () => toggleEdit() }, "Editar"),
      h(
        "button",
        { type: "button", class: "btn btn--reject", onclick: () => decide("reject") },
        "Rejeitar",
      ),
    ),
    msg,
    editBox,
  );

  function toggleEdit() {
    editBox.hidden = !editBox.hidden;
    if (!editBox.hidden && !editBuilt) {
      editBox.append(buildEditForm(a));
      editBuilt = true;
    }
  }

  async function decide(decision, edited) {
    const btns = card.querySelectorAll("button");
    btns.forEach((b) => (b.disabled = true));
    msg.replaceChildren(
      h(
        "div",
        { class: "row", style: "font-size:13px;color:var(--ink-muted)" },
        h("span", { class: "spinner" }),
        "Registrando decisão…",
      ),
    );
    try {
      const body = { decision, notes: $("#notes").value };
      if (edited) body.edited = edited;
      await apiFetch(`/v1/assessments/${encodeURIComponent(id)}/decision`, {
        method: "POST",
        body: JSON.stringify(body),
      });
      toast(`Decisão registrada: ${decisionText(decision)}`);
      route();
    } catch (err) {
      btns.forEach((b) => (b.disabled = false));
      if (err.status === 409) {
        toast("Esta avaliação já foi decidida.");
        route();
        return;
      }
      let extra = "";
      if (err.code === "unknown_clause" && err.details && err.details.clause_ids) {
        extra = ` — cláusula(s) desconhecida(s): ${err.details.clause_ids.join(", ")}`;
      }
      msg.replaceChildren(banner("error", errText(err) + extra));
    }
  }

  function buildEditForm(assessment) {
    const wrap = h("div", { class: "stack" });
    const vSel = h(
      "select",
      { id: "e-verdict" },
      ...["compatible", "incompatible", "insufficient_information"].map((v) =>
        h("option", { value: v, selected: v === assessment.verdict }, VERDICT_LABEL[v]),
      ),
    );
    const reasoning = h("textarea", { id: "e-reasoning", rows: "3", lang: "pt-BR" });
    reasoning.value = assessment.reasoning || "";
    const action = h("textarea", { id: "e-action", rows: "2", lang: "pt-BR" });
    action.value = assessment.recommended_action || "";
    const conf = h("input", {
      id: "e-conf",
      type: "text",
      class: "input-mono",
      value: String(assessment.confidence ?? 0.5),
    });

    const citeWrap = h("div", { class: "stack" });
    const rows = [];

    function addCiteRow(c) {
      const clauseTypeSel = h(
        "select",
        { dataset: { field: "clause_type" } },
        ...Object.entries(CLAUSE_TYPE_LABEL).map(([k, lbl]) =>
          h("option", { value: k, selected: (c.clause_type || "other") === k }, lbl),
        ),
      );
      const cardRow = h(
        "div",
        { class: "cite-edit-card" },
        h(
          "div",
          { class: "cite-edit-grid" },
          mini("clause_id", "ID da cláusula", c.clause_id),
          mini("document_id", "ID do documento", c.document_id),
          mini("susep_process", "Processo SUSEP", c.susep_process),
          clauseTypeSel,
        ),
        h(
          "div",
          { style: "margin-top:6px;text-align:right" },
          h(
            "button",
            {
              type: "button",
              class: "btn btn--sm",
              onclick: () => {
                citeWrap.removeChild(cardRow);
                rows.splice(rows.indexOf(entry), 1);
              },
            },
            "Remover",
          ),
        ),
      );
      const entry = { row: cardRow };
      rows.push(entry);
      citeWrap.append(cardRow);
    }

    function mini(fieldKey, placeholder, val) {
      const i = h("input", {
        type: "text",
        class: "input-mono",
        placeholder,
        value: val || "",
      });
      i.dataset.field = fieldKey;
      return i;
    }

    (assessment.citations || []).forEach(addCiteRow);

    wrap.append(
      h(
        "p",
        { class: "faint", style: "font-size:12px;margin:0" },
        "Sua revisão será registrada separadamente, mantendo intacto o parecer original do sistema.",
      ),
      field("Veredito revisado", vSel),
      field("Justificativa revisada", reasoning),
      field("Ação recomendada", action),
      field("Confiança (0 a 1)", conf),
      h("div", {}, h("label", {}, "Citações de suporte (mínimo 1)"), citeWrap),
      h(
        "div",
        { class: "btn-row" },
        h(
          "button",
          {
            type: "button",
            class: "btn btn--sm",
            onclick: () =>
              addCiteRow({
                susep_process: assessment.citations?.[0]?.susep_process || "",
                clause_type: "coverage",
              }),
          },
          "+ Adicionar citação",
        ),
        h(
          "button",
          { type: "button", class: "btn btn--sm btn--primary", onclick: submitEdit },
          "Salvar edição",
        ),
      ),
    );
    return wrap;

    function submitEdit() {
      const citations = rows.map((entry) => {
        const controls = entry.row.querySelectorAll("[data-field]");
        const o = {};
        controls.forEach((ctrl) => (o[ctrl.dataset.field] = ctrl.value.trim()));
        const orig = (assessment.citations || []).find((c) => c.clause_id === o.clause_id);
        o.excerpt = orig ? orig.excerpt : o.clause_id;
        o.relevance_score = orig ? orig.relevance_score : null;
        o.retrieval_source = orig ? orig.retrieval_source : "rerank";
        return o;
      });
      if (!citations.length) {
        msg.replaceChildren(banner("error", "Uma edição exige pelo menos uma citação."));
        return;
      }
      decide("edit", {
        verdict: vSel.value,
        reasoning: reasoning.value.trim(),
        recommended_action: action.value.trim(),
        confidence: Number(conf.value) || 0,
        citations,
      });
    }
  }

  function field(label, control) {
    return h("div", { class: "field", style: "margin-bottom:4px" }, h("label", {}, label), control);
  }

  return card;
}

// --- Analyst Decision Summary (Sticky Right Rail when decided) ------------
function decisionSummaryCard(decision) {
  const d = decision || {};
  const key = d.decision || "decided";
  const summaryCopy =
    d.decision === "approve"
      ? "Parecer aprovado conforme recomendado pelo sistema."
      : d.decision === "reject"
        ? "Parecer rejeitado pelo analista. O registro original permanece preservado."
        : d.decision === "edit"
          ? "Parecer revisado pelo analista. Confira a versão editada ao lado."
          : "Decisão registrada.";

  const hasNotes = Boolean(d.notes && d.notes.trim());

  return h(
    "div",
    { class: `card decision-card decision-card--${key}` },
    h("div", { class: "card-title-sm" }, "Decisão do analista"),
    h(
      "div",
      { class: "row-between", style: "margin-bottom:10px" },
      h("span", { class: `pill pill--lg pill--${key}` }, decisionText(d.decision)),
      h("span", { class: "mono faint", style: "font-size:12px" }, formatDateTime(d.decided_at)),
    ),
    h("p", { class: "muted", style: "font-size:13px;margin:0" }, summaryCopy),
    h(
      "div",
      { class: hasNotes ? "decision-notes" : "decision-notes decision-notes--empty", lang: "pt-BR" },
      hasNotes ? d.notes.trim() : "Sem observações adicionais.",
    ),
  );
}

// --- Collapsible Audit Trail (LangSmith-style with inline dark JSON) ------
async function loadAuditAccordion(host, id) {
  const placeholder = h(
    "div",
    { class: "card card--subtle", style: "padding:14px 18px" },
    h(
      "div",
      { class: "row", style: "font-size:13px;color:var(--ink-muted)" },
      h("span", { class: "spinner" }),
      "Carregando Audit Trail…",
    ),
  );
  host.replaceChildren(placeholder);

  try {
    const trail = await apiFetch(`/v1/assessments/${encodeURIComponent(id)}/audit`);
    const entries = trail.entries || [];
    const models = [...new Set(entries.map((e) => e.model).filter(Boolean))];
    const totalTokens = entries.reduce((sum, e) => sum + (e.total_tokens || 0), 0);

    const summaryParts = [`${entries.length} ${entries.length === 1 ? "etapa" : "etapas"}`];
    if (models.length) {
      summaryParts.push(models.length === 1 ? models[0] : `${models.length} modelos`);
    }
    if (totalTokens > 0) {
      summaryParts.push(`${formatInt(totalTokens)} tokens`);
    }

    const details = h(
      "details",
      { class: "audit-accordion" },
      h(
        "summary",
        { class: "audit-summary" },
        h(
          "div",
          { class: "audit-summary-left" },
          h("span", { class: "audit-summary-title" }, "Audit Trail"),
          h("span", { class: "audit-summary-meta" }, `· ${summaryParts.join(" · ")}`),
        ),
        iconChevron(16),
      ),
      h(
        "div",
        { class: "audit-body" },
        entries.length
          ? auditTable(entries)
          : h(
              "p",
              { class: "muted", style: "padding:16px 18px;margin:0;font-size:13px" },
              "Nenhum evento registrado no Audit Trail para esta execução.",
            ),
      ),
    );
    host.replaceChildren(details);
  } catch (err) {
    host.replaceChildren(
      banner("warn", `Não foi possível carregar o Audit Trail — ${errText(err)}`),
    );
  }
}

function auditTable(entries) {
  const table = h(
    "table",
    { class: "audit" },
    h(
      "thead",
      {},
      h(
        "tr",
        {},
        ...["#", "Etapa / Ação", "Modelo / Tokens", "Conf.", "Payload", "Horário"].map((col) =>
          h("th", {}, col),
        ),
      ),
    ),
  );

  const tbody = h("tbody", {});
  for (const e of entries) {
    const isDecision = Boolean(e.action && e.action.startsWith("human_decision:"));
    const tokenText = e.total_tokens != null ? `${formatInt(e.total_tokens)} tokens` : null;
    const tokenTitle =
      e.total_tokens != null
        ? `Input: ${e.input_tokens ?? "—"} · Output: ${e.output_tokens ?? "—"} · Total: ${e.total_tokens}`
        : "";

    const detailCell = h("td", { class: "cell-wrap" });
    if (e.node_input) {
      detailCell.append(h("div", { class: "mono", style: "font-size:11px" }, e.node_input));
    }

    let jsonRow = null;
    let payloadBtn = null;

    if (e.payload) {
      const jsonText = JSON.stringify(e.payload, null, 2);
      const nodeTitle = `${NODE_LABEL[e.node] || e.node} — ${actionText(e.action)}`;

      const toggleJson = () => {
        if (!jsonRow) return;
        const willOpen = jsonRow.hidden;
        jsonRow.hidden = !willOpen;
        payloadBtn.classList.toggle("is-open", willOpen);
        payloadBtn.textContent = willOpen ? "Ocultar JSON" : "Ver JSON";
      };

      payloadBtn = h(
        "button",
        {
          type: "button",
          class: "audit-payload-btn",
          style: e.node_input ? "margin-top:6px" : "",
          onclick: toggleJson,
        },
        "Ver JSON",
      );
      detailCell.append(payloadBtn);

      jsonRow = h(
        "tr",
        { class: "audit-json-row", hidden: true },
        h(
          "td",
          { colspan: "6" },
          darkJsonBlock({
            label: `JSON · Etapa #${e.sequence} · ${nodeTitle}`,
            jsonText,
            onClose: toggleJson,
          }),
        ),
      );
    }

    if (!e.node_input && !e.payload) {
      detailCell.textContent = "—";
    }

    const d = e.timestamp ? new Date(e.timestamp) : null;
    const timeCell =
      d && !Number.isNaN(d.getTime())
        ? h(
            "td",
            { class: "cell-time", title: DATE_FMT.format(d) },
            h("div", {}, DATE_ONLY_FMT.format(d)),
            h("div", {}, TIME_ONLY_FMT.format(d)),
          )
        : h("td", { class: "cell-time" }, "—");

    const modelCell = h(
      "td",
      { class: "cell-stack", title: tokenTitle },
      h("div", { class: "audit-model" }, e.model || "—"),
      tokenText ? h("div", { class: "audit-secondary mono" }, tokenText) : null,
    );

    tbody.append(
      h(
        "tr",
        { class: isDecision ? "audit-row--decision" : "" },
        h("td", { class: "cell-mono" }, String(e.sequence)),
        h(
          "td",
          { class: "cell-stack" },
          h("div", { class: "audit-primary" }, NODE_LABEL[e.node] || e.node),
          h("div", { class: "audit-secondary" }, actionText(e.action)),
        ),
        modelCell,
        h("td", { class: "cell-mono" }, e.confidence != null ? pct(e.confidence) : "—"),
        detailCell,
        timeCell,
      ),
    );

    if (jsonRow) tbody.append(jsonRow);
  }
  table.append(tbody);
  return h("div", { class: "audit-wrap" }, table);
}

// ===========================================================================
// VIEW 3: Unified & Deduplicated History
// ===========================================================================
async function viewHistory() {
  const root = h("div", {});
  render(root);

  root.append(
    h(
      "div",
      { class: "page-header" },
      h("h1", {}, "Histórico de avaliações"),
      h(
        "p",
        { class: "page-subtitle" },
        "Lista unificada das avaliações persistidas no servidor e execuções em andamento nesta sessão.",
      ),
    ),
    h("div", { class: "loading-state" }, h("span", { class: "spinner" }), "Carregando histórico…"),
  );

  let serverRows = [];
  let serverErr = null;
  try {
    serverRows = await apiFetch("/v1/assessments?limit=50");
  } catch (err) {
    serverErr = err;
  }

  // Merge and deduplicate strictly by assessment_id (server state wins)
  const mergedMap = new Map();
  for (const a of serverRows) {
    mergedMap.set(a.assessment_id, {
      id: a.assessment_id,
      claim: a.claim_id,
      status: a.status,
      verdict: a.verdict,
      createdAt: a.created_at,
      sortTime: Date.parse(a.created_at) || 0,
      localOnly: false,
    });
  }
  for (const r of recents()) {
    if (!r || !r.assessment_id) continue;
    if (mergedMap.has(r.assessment_id)) continue;
    mergedMap.set(r.assessment_id, {
      id: r.assessment_id,
      claim: r.claim_id,
      status: r.status,
      verdict: r.verdict,
      createdAt: r.at ? new Date(r.at).toISOString() : null,
      sortTime: r.at || 0,
      localOnly: true,
    });
  }

  const allItems = [...mergedMap.values()].sort((x, y) => y.sortTime - x.sortTime);
  let activeFilter = "all";

  const toolbar = h("div", { class: "history-toolbar" });
  const listHost = h("div", {});

  const content = h(
    "div",
    {},
    h(
      "div",
      { class: "page-header" },
      h("h1", {}, "Histórico de avaliações"),
      h(
        "p",
        { class: "page-subtitle" },
        "Lista unificada das avaliações persistidas no servidor e execuções em andamento nesta sessão.",
      ),
    ),
    serverErr ? banner("error", errText(serverErr), viewHistory) : null,
    toolbar,
    listHost,
  );
  root.replaceChildren(content);

  function renderFiltered() {
    const counts = {
      all: allItems.length,
      awaiting_review: allItems.filter((i) => i.status === "awaiting_review").length,
      decided: allItems.filter((i) => i.status === "decided").length,
    };

    const tabs = [
      { key: "all", label: "Todos", count: counts.all },
      { key: "awaiting_review", label: "Aguardando revisão", count: counts.awaiting_review },
      { key: "decided", label: "Decididos", count: counts.decided },
    ];

    toolbar.replaceChildren(
      h(
        "div",
        { class: "filter-tabs", role: "tablist", "aria-label": "Filtrar por status" },
        ...tabs.map((t) =>
          h(
            "button",
            {
              type: "button",
              role: "tab",
              "aria-selected": String(activeFilter === t.key),
              class: `filter-tab${activeFilter === t.key ? " is-active" : ""}`,
              onclick: () => {
                activeFilter = t.key;
                renderFiltered();
              },
            },
            t.label,
            h("span", { class: "filter-count" }, String(t.count)),
          ),
        ),
      ),
      h("a", { href: "#/", class: "btn btn--primary btn--sm" }, "+ Nova avaliação"),
    );

    const visible =
      activeFilter === "all"
        ? allItems
        : allItems.filter((item) => item.status === activeFilter);

    if (!visible.length) {
      listHost.replaceChildren(
        h(
          "div",
          { class: "empty-state" },
          h(
            "p",
            {},
            activeFilter === "all"
              ? "Nenhuma avaliação encontrada ainda."
              : `Nenhuma avaliação com status "${tabs.find((t) => t.key === activeFilter)?.label}".`,
          ),
          h("a", { href: "#/", class: "btn btn--primary btn--sm" }, "Iniciar primeira avaliação"),
        ),
      );
      return;
    }

    const list = h("div", { class: "history-list" });
    for (const item of visible) {
      list.append(
        h(
          "a",
          { class: "history-row", href: `#/a/${encodeURIComponent(item.id)}` },
          h(
            "div",
            { class: "history-row-main" },
            h(
              "div",
              { class: "history-row-top" },
              h("span", { class: "history-claim" }, item.claim || shortId(item.id)),
              item.verdict
                ? h("span", { class: `pill pill--${item.verdict}` }, verdictText(item.verdict))
                : null,
              item.localOnly
                ? h("span", { class: "pill pill--ghost" }, "Sessão local")
                : null,
            ),
            h(
              "div",
              { class: "history-row-sub" },
              copyableId(item.id),
              h("span", { "aria-hidden": "true" }, "·"),
              h("span", { class: "mono" }, formatDateTime(item.createdAt)),
            ),
          ),
          h(
            "div",
            { class: "history-row-right" },
            h(
              "span",
              { class: `pill pill--${item.status || "neutral"}` },
              statusText(item.status),
            ),
            h("span", { class: "history-arrow", "aria-hidden": "true" }, "→"),
          ),
        ),
      );
    }
    listHost.replaceChildren(list);
  }

  renderFiltered();
}

// ===========================================================================
// Shared API helper
// ===========================================================================
async function clauseContext(citations) {
  const ids = [...new Set((citations || []).map((c) => c.clause_id))];
  if (!ids.length) return {};
  try {
    const q = ids.map((i) => `clause_id=${encodeURIComponent(i)}`).join("&");
    const res = await apiFetch(`/demo/api/clause-context?${q}`);
    return res.contexts || {};
  } catch {
    return {};
  }
}
