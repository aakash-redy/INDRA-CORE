import { useState, useRef, useEffect, useCallback, type ReactNode } from "react";
import {
  ArrowUp, Copy, Check, Box, Maximize2, Minimize2, ZoomIn, ZoomOut, RotateCw,
  X, Plus, AlertCircle, Loader2, ChevronDown,
} from "lucide-react";
import ChassisViewer, { loadChassisParts, loadModuleParts, type AssemblyPart } from "./Chassisviewer";

// ─────────────────────────────────────────────────────────────────────────────
// TYPES & CONFIG
// ─────────────────────────────────────────────────────────────────────────────
declare global {
  namespace JSX {
    interface IntrinsicElements {
      "model-viewer": any;
    }
  }
}

const getEnvVar = (key: string, fallback = "") => (import.meta as any).env?.[key] || fallback;
const API_URL = getEnvVar("VITE_API_URL", "http://localhost:8000");
const MAX_MESSAGE_LENGTH = 1000;
const REQUEST_TIMEOUT_MS = 60_000;
const isDesktop = () => window.matchMedia("(min-width: 768px)").matches;

interface Citation {
  rule_id?: string;
  section?: string;
  content: string;
}

interface CadNode {
  rule_id: string;
  cad_node_name: string;
  relevance_score?: number;
}

interface ModelMetadata {
  name: string;
  category: string;
  tags: string[];
  description?: string;
  fileSize?: string;
  cad_nodes?: CadNode[];
}

interface Message {
  id: string;
  role: "user" | "bot" | "error";
  text: string;
  citations?: Citation[];
  model_url?: string;
  model_metadata?: ModelMetadata;
  cad_nodes?: CadNode[];
  highlight_meshes?: string[];
  context_meshes?: string[];
  timestamp: number;
  retryText?: string;
  focus_parts?: string[];
}

type IsolationMode = "ghost" | "hidden";

// ─────────────────────────────────────────────────────────────────────────────
// MODULE REGISTRY (Formula Bharat + Weekly Learning Modules)
// ─────────────────────────────────────────────────────────────────────────────
interface WorkspaceModule {
  id: string;
  label: string;
  endpoint: string;
  subtitle: string;
  placeholder: string;
  thinkingText: string;
  viewerButtonLabel: string;
  heroButtonLabel: string;
  assemblyTitle: string;
  assemblyDescription: string;
}

const MODULES: WorkspaceModule[] = [
  {
    id: "fb",
    label: "Formula Bharat",
    endpoint: "/ask_indra",
    subtitle: "Every rulebook question, answered with the rule and the part.",
    placeholder: "Ask about a rule (e.g., Side impact structure T.3.15)",
    thinkingText: "Searching the rulebook",
    viewerButtonLabel: "3D Chassis",
    heroButtonLabel: "Explore 3D Chassis Assembly",
    assemblyTitle: "Formula Bharat Spaceframe Chassis",
    assemblyDescription:
      "Complete Formula Bharat Spaceframe Chassis (Section T.3 Primary Structure) — 9 compliant structural sub-assemblies.",
  },
  {
    id: "ppe",
    label: "Piston Engine",
    endpoint: "/ask_module/ppe",
    subtitle: "Reciprocating piston-propeller aircraft engines, explained from first principles.",
    placeholder: "Ask about piston engines (e.g., Why use sodium-filled valves?)",
    thinkingText: "Searching module notes",
    viewerButtonLabel: "3D Engine",
    heroButtonLabel: "Explore 3D Piston Engine",
    assemblyTitle: "Reciprocating Piston-Propeller Engine",
    assemblyDescription:
      "Reciprocating Piston-Propeller Aircraft Engine — interactive multi-part 3D assembly.",
  },
];

const cleanKey = (s: string) => s.toLowerCase().replace(/%20/g, "").replace(/[^a-z0-9]/g, "");

const findMatchingPart = (parts: AssemblyPart[], urlOrName?: string | null): AssemblyPart | undefined => {
  if (!urlOrName || parts.length === 0) return undefined;
  const target = cleanKey(urlOrName);
  if (!target) return undefined;
  return [...parts]
    .sort((a, b) => b.name.length - a.name.length)
    .find((s) => {
      const name = cleanKey(s.name);
      return !!name && (target.includes(name) || (target.length >= 3 && name.includes(target)));
    });
};

// Minimal Markdown (headings, lists, bold, code) plus citation tokens, with no extra dependency.
// Matches [CITE:x], [Section: x], [Rule x] and bare rule IDs such as [T.3.14.1] or [T.3.1, T.3.2].
const RULE_ID = String.raw`[A-Z]{1,3}\.?\d+(?:\.\d+)+`;
const INLINE_RE = new RegExp(
  String.raw`\*\*(.+?)\*\*|\x60([^\x60]+)\x60|\[(?:(?:CITE:|Section:|Rule )\s*([^\]]+)|(${RULE_ID}(?:\s*[,;]\s*${RULE_ID})*))\]`,
  "g",
);

type RenderCite = (value: string, key: string) => ReactNode;

const renderInline = (text: string, cite: RenderCite, prefix: string): ReactNode[] => {
  const out: ReactNode[] = [];
  let last = 0;
  for (const m of text.matchAll(INLINE_RE)) {
    const at = m.index ?? 0;
    const key = `${prefix}-${at}`;
    if (at > last) out.push(text.slice(last, at));
    const [whole, bold, code, tagged, bare] = m;
    if (bold) out.push(<strong key={key}>{renderInline(bold, cite, key)}</strong>);
    else if (code) out.push(<code key={key} className="font-mono text-[0.9em]">{code}</code>);
    else {
      const values = tagged ? [tagged.split("|")[0].trim()] : bare.split(/[,;]/).map((v) => v.trim());
      values.forEach((v, i) => out.push(cite(v, `${key}-${i}`)));
    }
    last = at + whole.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
};

const renderRich = (text: string, cite: RenderCite): ReactNode =>
  text.split("\n").map((line, i) => {
    const heading = line.match(/^\s*#{1,6}\s+(.*)$/);
    const item = line.match(/^(\s*)([-*]|\d+\.)\s+(.*)$/);
    if (heading) return <p key={i} className="font-semibold mt-2">{renderInline(heading[1], cite, `${i}`)}</p>;
    if (item) {
      return (
        <div key={i} className="flex gap-2" style={{ paddingLeft: item[1].length * 6 }}>
          <span className="shrink-0">{/\d/.test(item[2]) ? item[2] : "•"}</span>
          <span>{renderInline(item[3], cite, `${i}`)}</span>
        </div>
      );
    }
    if (!line.trim()) return <div key={i} className="h-3" />;
    return <p key={i}>{renderInline(line, cite, `${i}`)}</p>;
  });

// Ambient opening animation
type Floater = { t: string; x: number; y: number; r: number; s: number; o: number; kind: "key" | "code" | "q" | "mark"; m?: boolean };
const FLOATERS: Floater[] = [
  { t: "why?", x: 7, y: 16, r: -8, s: 46, o: 0.9, kind: "key", m: true },
  { t: "when?", x: 62, y: 11, r: 5, s: 42, o: 0.9, kind: "key", m: true },
  { t: "what()?", x: 3, y: 45, r: -3, s: 36, o: 0.85, kind: "code" },
  { t: "what?()", x: 74, y: 43, r: 4, s: 36, o: 0.85, kind: "code" },
  { t: "when?", x: 36, y: 74, r: -5, s: 40, o: 0.9, kind: "key", m: true },
  { t: "Why is the wall 1.5 mm?", x: 22, y: 29, r: -6, s: 15, o: 0.9, kind: "q", m: true },
  { t: "Which rule applies here?", x: 66, y: 28, r: 4, s: 15, o: 0.9, kind: "q" },
  { t: "Is this even legal?", x: 10, y: 62, r: 7, s: 15, o: 0.9, kind: "q", m: true },
  { t: "Where do I measure from?", x: 62, y: 63, r: -5, s: 15, o: 0.9, kind: "q", m: true },
  { t: "Does this need a drawing?", x: 44, y: 22, r: 3, s: 14, o: 0.8, kind: "q" },
  { t: "Who checks this at tech inspection?", x: 18, y: 82, r: -3, s: 14, o: 0.8, kind: "q" },
  { t: "Minimum or maximum?", x: 70, y: 79, r: 5, s: 14, o: 0.8, kind: "q" },
  { t: "?", x: 38, y: 14, r: 12, s: 22, o: 0.7, kind: "mark" },
  { t: "( )", x: 82, y: 71, r: -10, s: 26, o: 0.7, kind: "mark" },
  { t: "?!", x: 52, y: 56, r: -14, s: 22, o: 0.6, kind: "mark" },
  { t: "( \\", x: 6, y: 78, r: 8, s: 26, o: 0.7, kind: "mark", m: true },
];

const motion = (i: number) => ({
  dur: 9 + ((i * 37) % 7),
  delay: -0.8 * i,
  dx: ((i * 53) % 40) - 20,
  dy: ((i * 29) % 40) - 20,
  dr: ((i * 11) % 15) - 7,
});

const T = {
  bg: "#FBFBFD", ink: "#1D1D1F", mute: "#6E6E73", line: "#E8E8ED",
  fill: "#F2F2F7", accent: "#0A64D8",
};

const CONTEXT_BLUE: [number, number, number, number] = [0.045, 0.22, 0.93, 0.25];
const HIDDEN_RGBA: [number, number, number, number] = [0, 0, 0, 0];

export default function IndraWorkspace() {
  // ── Module state ──
  const [activeModuleId, setActiveModuleId] = useState<string>("fb");
  const currentModule = MODULES.find((m) => m.id === activeModuleId) ?? MODULES[0];

  // ── Chat state ──
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [isThinking, setIsThinking] = useState(false);
  const [copied, setCopied] = useState<string | null>(null);
  const [openCite, setOpenCite] = useState<{ msg: string; key: string } | null>(null);

  // ── 3D state ──
  const [moduleParts, setModuleParts] = useState<AssemblyPart[]>([]);
  const [activeModelUrl, setActiveModelUrl] = useState<string | null>(null);
  const [activeModelMetadata, setActiveModelMetadata] = useState<ModelMetadata | null>(null);
  const [isMultiPartAssembly, setIsMultiPartAssembly] = useState(false);
  const [highlightMeshes, setHighlightMeshes] = useState<string[]>([]);
  const [contextMeshes, setContextMeshes] = useState<string[]>([]);
  const [isolatedParts, setIsolatedParts] = useState<string[]>([]);
  const [isolationMode, setIsolationMode] = useState<IsolationMode>("ghost");
  const [isModelLoading, setIsModelLoading] = useState(false);
  const [is3DFullscreen, setIs3DFullscreen] = useState(false);
  const [showPanel, setShowPanel] = useState(true);
  const [viewerKey, setViewerKey] = useState(0); // bumping this remounts the viewer (Reset view)

  // Load multi-part .glb assembly for the active module
  useEffect(() => {
    let cancelled = false;
    setModuleParts([]);
    const loader = activeModuleId === "fb" ? loadChassisParts() : loadModuleParts(activeModuleId);
    loader.then((rows) => {
      if (!cancelled) setModuleParts(rows);
    });
    return () => { cancelled = true; };
  }, [activeModuleId]);

  // ── Refs ──
  const bottomRef = useRef<HTMLDivElement>(null);
  const modelViewerRef = useRef<any>(null);
  const assemblyViewerRefs = useRef<Record<string, any>>({});
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const requestRef = useRef<AbortController | null>(null);
  const originalMaterialsRef = useRef<Map<string, number[]>>(new Map());

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, isThinking]);

  // Auto-grow composer
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 160) + "px";
  }, [input]);

  // Esc closes the viewer
  useEffect(() => {
    if (!activeModelUrl) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (is3DFullscreen) setIs3DFullscreen(false);
      else {
        setActiveModelUrl(null);
        setIsMultiPartAssembly(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [activeModelUrl, is3DFullscreen]);

  // ─────────────────────────────────────────────────────────────────────────
  // SINGLE-MODEL FALLBACK MATERIAL LOGIC (for modules with a single .glb)
  // ─────────────────────────────────────────────────────────────────────────
  const matchesMeshName = (matName: string, targets: string[]) => {
    if (targets.length === 0) return false;
    const clean = (s: string) => s.toLowerCase().replace(/[_\-\s]/g, "");
    const cleanMat = clean(matName);
    return targets.some((t) => cleanMat.includes(clean(t)) || clean(t).includes(cleanMat));
  };

  const applySingleModelStates = useCallback(() => {
    if (isMultiPartAssembly) return;
    const mv = modelViewerRef.current;
    if (!mv?.model?.materials) return;
    const activeTargets = isolatedParts.length > 0 ? isolatedParts : highlightMeshes;
    const siblingTargets = isolatedParts.length > 0 ? highlightMeshes.filter((m) => !isolatedParts.includes(m)) : [];

    mv.model.materials.forEach((mat: any, i: number) => {
      const matName = mat.name || `Unnamed_Material_${i}`;
      mat.name = matName;
      const origColor = originalMaterialsRef.current.get(matName) ?? [0.8, 0.8, 0.8, 1];
      if (activeTargets.length === 0 || matchesMeshName(matName, activeTargets)) {
        mat.pbrMetallicRoughness.setBaseColorFactor(origColor);
        mat.setAlphaMode("OPAQUE");
      } else if (matchesMeshName(matName, siblingTargets)) {
        mat.pbrMetallicRoughness.setBaseColorFactor([CONTEXT_BLUE[0], CONTEXT_BLUE[1], CONTEXT_BLUE[2], 0.4]);
        mat.setAlphaMode("BLEND");
      } else if (matchesMeshName(matName, contextMeshes)) {
        mat.pbrMetallicRoughness.setBaseColorFactor(CONTEXT_BLUE);
        mat.setAlphaMode("BLEND");
      } else {
        mat.pbrMetallicRoughness.setBaseColorFactor(isolationMode === "hidden" ? HIDDEN_RGBA : CONTEXT_BLUE);
        mat.setAlphaMode("BLEND");
      }
    });
  }, [isMultiPartAssembly, isolatedParts, highlightMeshes, contextMeshes, isolationMode]);

  useEffect(() => {
    if (activeModelUrl && !isMultiPartAssembly) applySingleModelStates();
  }, [applySingleModelStates, activeModelUrl, isMultiPartAssembly]);

  useEffect(() => {
    if (isMultiPartAssembly) return;
    const mv = modelViewerRef.current;
    if (!mv) return;
    const handleModelReady = () => {
      mv.model?.materials?.forEach((mat: any, i: number) => {
        const matName = mat.name || `Unnamed_Material_${i}`;
        mat.name = matName;
        if (!originalMaterialsRef.current.has(matName)) {
          originalMaterialsRef.current.set(matName, [...(mat.pbrMetallicRoughness?.baseColorFactor ?? [0.8, 0.8, 0.8, 1])]);
        }
      });
      setIsModelLoading(false);
      applySingleModelStates();
    };
    const handleError = () => setIsModelLoading(false);
    mv.addEventListener("load", handleModelReady);
    mv.addEventListener("error", handleError);
    return () => {
      mv.removeEventListener("load", handleModelReady);
      mv.removeEventListener("error", handleError);
    };
  }, [activeModelUrl, isMultiPartAssembly, applySingleModelStates, viewerKey]);

  // ── Actions ──
  const openAssemblyViewer = (focusedPartNames?: string[]) => {
    if (moduleParts.length === 0) return;
    setIsMultiPartAssembly(true);
    setActiveModelUrl(moduleParts[0].model_url);
    setActiveModelMetadata({
      name: currentModule.assemblyTitle,
      category: currentModule.id,
      tags: [],
      description: currentModule.assemblyDescription,
    });
    setHighlightMeshes(moduleParts.map((s) => s.name));
    setContextMeshes([]);
    setIsolatedParts(focusedPartNames?.length ? focusedPartNames : []);
    setIsModelLoading(false);
    setShowPanel(true);
  };

  const handle3DModelLoad = (url: string, meta?: ModelMetadata, highlights: string[] = [], contexts: string[] = []) => {
    // Check if the returned model belongs to the active module's multi-part assembly
    const matchedParts = [
      ...highlights.map((h) => findMatchingPart(moduleParts, h)),
      ...(meta?.tags ?? []).map((t) => findMatchingPart(moduleParts, t)),
      findMatchingPart(moduleParts, url),
      findMatchingPart(moduleParts, meta?.name),
    ].filter((p): p is AssemblyPart => !!p);

    const uniqueNames = [...new Set(matchedParts.map((p) => p.name))];
    const belongsToAssembly =
      moduleParts.length > 0 &&
      (uniqueNames.length > 0 ||
        meta?.category?.toLowerCase() === (activeModuleId === "fb" ? "chassis" : activeModuleId));

    if (belongsToAssembly) {
      openAssemblyViewer(uniqueNames);
      return;
    }

    // Fallback for single-GLB models
    const needsLoad = isMultiPartAssembly || url !== activeModelUrl;
    setIsMultiPartAssembly(false);
    if (needsLoad) originalMaterialsRef.current.clear();
    setActiveModelUrl(url);
    setActiveModelMetadata(meta ?? null);
    setHighlightMeshes(highlights);
    setContextMeshes(contexts);
    setIsolatedParts([]);
    setIsModelLoading(needsLoad);
    setShowPanel(true);
  };

  const newChat = () => {
    requestRef.current?.abort();
    requestRef.current = null;
    setIsThinking(false);
    setMessages([]);
    setActiveModelUrl(null);
    setIsMultiPartAssembly(false);
    setIs3DFullscreen(false);
    setOpenCite(null);
    textareaRef.current?.focus();
  };

  const switchModule = (nextId: string) => {
    if (nextId === activeModuleId) return;
    setActiveModuleId(nextId);
    newChat();
  };

  const sendMessage = async (text: string, isRetry = false) => {
    const sanitized = text.trim().slice(0, MAX_MESSAGE_LENGTH);
    if (!sanitized || isThinking) return;
    if (isRetry) {
      setMessages((p) => p.filter((m) => m.role !== "error"));
    } else {
      setMessages((p) => [...p, { id: crypto.randomUUID(), role: "user", text: sanitized, timestamp: Date.now() }]);
    }
    setInput("");
    setOpenCite(null);
    setIsThinking(true);

    const isFB = activeModuleId === "fb";
    const controller = new AbortController();
    requestRef.current = controller;
    const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    try {
      const res = await fetch(`${API_URL}${currentModule.endpoint}`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        signal: controller.signal,
        body: JSON.stringify(
          isFB ? { message: sanitized, domain: "Formula Bharat 2027 Full" } : { message: sanitized }
        ),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => null);
        throw new Error(body?.error ?? `The request failed (${res.status}). Please try again.`);
      }
      const data = await res.json();
      if (requestRef.current !== controller) return; // chat was reset or module switched

      if (isFB) {
        // Formula Bharat flow (unchanged)
        const queriedChassisPart = findMatchingPart(moduleParts, sanitized);
        const isGeneralChassisQuery = /\bchassis\b|\bspaceframe\b/i.test(sanitized);
        const resolvedModelUrl =
          data.model_url ||
          (queriedChassisPart
            ? queriedChassisPart.model_url
            : isGeneralChassisQuery && moduleParts[0]
              ? moduleParts[0].model_url
              : undefined);

        const hit: AssemblyPart | undefined =
          queriedChassisPart ?? data.highlight_meshes?.map((h: string) => findMatchingPart(moduleParts, h)).find(Boolean);
        const focusParts = hit || isGeneralChassisQuery ? (hit ? [hit.name] : []) : undefined;
        const buttonUrl = resolvedModelUrl ?? hit?.model_url;

        setMessages((p) => [
          ...p,
          {
            id: crypto.randomUUID(),
            role: "bot",
            text: data.answer,
            citations: data.citations,
            model_url: buttonUrl,
            focus_parts: focusParts,
            model_metadata:
              data.model_metadata ??
              (buttonUrl ? { name: currentModule.assemblyTitle, category: "chassis", tags: [] } : undefined),
            highlight_meshes: data.highlight_meshes ?? (queriedChassisPart ? [queriedChassisPart.name] : []),
            context_meshes: data.context_meshes ?? [],
            timestamp: Date.now(),
          },
        ]);

        // On phones the viewer covers the answer, so it opens only when tapped
        if (isDesktop()) {
          if (focusParts) openAssemblyViewer(focusParts);
          else if (resolvedModelUrl) handle3DModelLoad(resolvedModelUrl, data.model_metadata, data.highlight_meshes, data.context_meshes);
        }
      } else {
        // Weekly Learning Module flow (multi-part .glb assembly or single .glb)
        const matchedFromBackend = [
          ...(data.highlight_meshes ?? []),
          ...(data.model_metadata?.tags ?? []),
        ]
          .map((name: string) => findMatchingPart(moduleParts, name))
          .filter((p): p is AssemblyPart => !!p);

        const matchedFromQuery = findMatchingPart(moduleParts, sanitized);
        const focusedNames = [...new Set([
          ...matchedFromBackend.map((p) => p.name),
          ...(matchedFromQuery ? [matchedFromQuery.name] : []),
        ])];

        const resolvedModelUrl =
          data.model_url || (focusedNames.length > 0 && moduleParts[0] ? moduleParts[0].model_url : undefined);

        setMessages((p) => [
          ...p,
          {
            id: crypto.randomUUID(),
            role: "bot",
            text: data.answer,
            citations: data.citations,
            model_url: resolvedModelUrl,
            focus_parts: focusedNames.length > 0 && moduleParts.length > 0 ? focusedNames : undefined,
            model_metadata:
              data.model_metadata ??
              (resolvedModelUrl ? { name: currentModule.assemblyTitle, category: activeModuleId, tags: focusedNames } : undefined),
            highlight_meshes: focusedNames.length > 0 ? focusedNames : (data.highlight_meshes ?? []),
            context_meshes: data.context_meshes ?? [],
            timestamp: Date.now(),
          },
        ]);

        if (!isDesktop()) {
          // opens from the "View in 3D" button instead
        } else if (focusedNames.length > 0 && moduleParts.length > 0) {
          openAssemblyViewer(focusedNames);
        } else if (resolvedModelUrl) {
          handle3DModelLoad(resolvedModelUrl, data.model_metadata, data.highlight_meshes, data.context_meshes);
        }
      }
    } catch (err: any) {
      if (requestRef.current !== controller) return;
      const text = controller.signal.aborted
        ? "That took too long. Please try again."
        : err instanceof TypeError
          ? "Couldn't reach the service. Check your connection and try again."
          : err.message;
      setMessages((p) => [
        ...p,
        { id: crypto.randomUUID(), role: "error", text, retryText: sanitized, timestamp: Date.now() },
      ]);
    } finally {
      clearTimeout(timeout);
      if (requestRef.current === controller) setIsThinking(false);
    }
  };

  const copyText = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text.replace(/\[CITE:[^\]]+\]/g, ""));
      setCopied(id);
      setTimeout(() => setCopied(null), 1500);
    } catch { /* clipboard unavailable */ }
  };

  const renderTextWithCitations = (msg: Message) => {
    const find = (value: string) => {
      const k = value.toLowerCase();
      return msg.citations?.find((c) => c.rule_id?.toLowerCase() === k || c.section?.toLowerCase() === k);
    };
    const active = openCite?.msg === msg.id ? find(openCite.key) : undefined;

    const cite: RenderCite = (value, key) => {
      if (!find(value)) return <span key={key}>[{value}]</span>; // no source to show
      const isOpen = openCite?.msg === msg.id && openCite.key === value;
      return (
        <button
          key={key}
          onClick={() => setOpenCite(isOpen ? null : { msg: msg.id, key: value })}
          aria-expanded={isOpen}
          aria-label={value}
          className="indra-focus mx-0.5 px-1.5 rounded-md text-[12px] font-medium align-baseline transition-colors"
          style={{ background: isOpen ? T.accent : "#E8F0FC", color: isOpen ? "#fff" : T.accent }}
        >
          {value}
        </button>
      );
    };

    return (
      <>
        <div className="break-words">{renderRich(msg.text, cite)}</div>
        {active && (
          <div className="indra-pop mt-3 rounded-xl px-4 py-3 text-[14px] leading-relaxed" style={{ background: T.fill, color: T.ink }}>
            <div className="font-medium mb-1" style={{ color: T.mute }}>
              {active.rule_id ? `Rule ${active.rule_id}` : `Section: ${active.section}`}
            </div>
            {active.content}
          </div>
        )}
      </>
    );
  };

  const hasViewer = !!activeModelUrl;
  const splitView = hasViewer && !is3DFullscreen;
  const partLabel = (p: string) => {
    const found = moduleParts.find((s) => s.name === p);
    return found ? found.label : p.replace(/_mat$/gi, "").replace(/_/g, " ").trim();
  };

  const activeAssemblyDescription = (() => {
    if (!isMultiPartAssembly) return activeModelMetadata?.description;
    if (isolatedParts.length === 1) {
      return moduleParts.find((s) => s.name === isolatedParts[0])?.description || currentModule.assemblyDescription;
    }
    if (isolatedParts.length > 1) {
      return `Comparing ${isolatedParts.length} selected components in original CAD colors against translucent blue context.`;
    }
    return currentModule.assemblyDescription;
  })();

  // ─────────────────────────────────────────────────────────────────────────
  // RENDER
  // ─────────────────────────────────────────────────────────────────────────
  return (
    <div
      className="flex h-[100dvh] w-full"
      style={{ background: T.bg, color: T.ink, fontFamily: "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Inter', system-ui, sans-serif", letterSpacing: "-0.011em" }}
    >
      <style>{`
        @keyframes indraRise { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
        @keyframes indraPop { from { opacity: 0; transform: scale(.98); } to { opacity: 1; transform: none; } }
        @keyframes indraDot { 0%,80%,100% { opacity: .25; } 40% { opacity: 1; } }
        @keyframes indraFloat {
          0%   { opacity: 0; transform: translate(calc(var(--dx) * -2px), calc(var(--dy) * -2px)) rotate(calc(var(--r) - var(--dr))) scale(.7); }
          7%   { opacity: var(--o); transform: translate(calc(var(--dx) * -1.9px), calc(var(--dy) * -1.9px)) rotate(var(--r)) scale(1.1); }
          13%  { opacity: var(--o); transform: translate(calc(var(--dx) * -1.7px), calc(var(--dy) * -1.7px)) rotate(var(--r)) scale(1); }
          86%  { opacity: var(--o); transform: translate(calc(var(--dx) * 1.5px), calc(var(--dy) * 1.5px)) rotate(calc(var(--r) + var(--dr))) scale(1); }
          100% { opacity: 0; transform: translate(calc(var(--dx) * 2px), calc(var(--dy) * 2px)) rotate(calc(var(--r) + var(--dr))) scale(1.03); }
        }
        .indra-float { position: absolute; white-space: nowrap; pointer-events: none; user-select: none; opacity: 0;
          animation: indraFloat var(--t) linear var(--d) infinite both; }
        .indra-rise { animation: indraRise .28s ease-out both; }
        .indra-pop { animation: indraPop .18s ease-out both; }
        .indra-focus:focus-visible, .indra-btn:focus-visible { outline: 2px solid ${T.accent}; outline-offset: 2px; }
        .indra-glass { background: rgba(255,255,255,.78); backdrop-filter: saturate(180%) blur(24px); -webkit-backdrop-filter: saturate(180%) blur(24px); }
        @media (prefers-reduced-motion: reduce) { .indra-rise, .indra-pop { animation: none; } .indra-float { animation: none; opacity: var(--o); transform: rotate(var(--r)); } .indra-dot { animation: none !important; } }
      `}</style>

      {/* ── CHAT ── */}
      <main
        className={`relative flex flex-col h-full min-w-0 transition-[width] duration-500 ease-[cubic-bezier(0.32,0.72,0,1)] ${splitView ? "w-full md:w-1/2" : "w-full"}`}
        style={splitView ? { borderRight: `1px solid ${T.line}` } : undefined}
      >
        {messages.length === 0 && (
          <div aria-hidden className="absolute inset-0 overflow-hidden z-0">
            {FLOATERS.map((f, i) => {
              const m = motion(i);
              const look =
                f.kind === "key" ? { color: T.ink, fontWeight: 600, letterSpacing: "-0.03em" }
                : f.kind === "code" ? { color: T.accent, fontWeight: 600, fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace", letterSpacing: "-0.04em" }
                : f.kind === "q" ? { color: T.mute, fontWeight: 500 }
                : { color: "#A1A1A6", fontWeight: 500 };
              return (
                <span
                  key={i}
                  className={`indra-float ${f.m ? "" : "hidden sm:block"}`}
                  style={{
                    left: `${f.x}%`, top: `${f.y}%`, fontSize: f.s,
                    ["--r" as any]: `${f.r}deg`, ["--o" as any]: f.o, ["--d" as any]: `${m.delay}s`, ["--t" as any]: `${m.dur}s`,
                    ["--dx" as any]: m.dx, ["--dy" as any]: m.dy, ["--dr" as any]: `${m.dr}deg`,
                    ...look,
                  }}
                >
                  {f.t}
                </span>
              );
            })}
          </div>
        )}

        <header className="shrink-0 h-14 flex items-center justify-between gap-2 px-3 sm:px-5 indra-glass sticky top-0 z-10" style={{ borderBottom: `1px solid ${T.line}` }}>
          <div className="flex items-center gap-2 sm:gap-3">
            <h1 className="text-[17px] font-semibold tracking-[0.06em]">INDRA</h1>
            <div role="tablist" aria-label="Knowledge module" className="flex p-0.5 rounded-full" style={{ background: T.fill }}>
              {MODULES.map((mod) => {
                const active = mod.id === activeModuleId;
                return (
                  <button
                    key={mod.id}
                    role="tab"
                    aria-selected={active}
                    onClick={() => switchModule(mod.id)}
                    className="indra-btn whitespace-nowrap px-2 sm:px-3 h-7 rounded-full text-[12px] font-medium transition-all"
                    style={
                      active
                        ? { background: "#fff", color: T.ink, boxShadow: "0 1px 3px rgba(0,0,0,.10)" }
                        : { color: T.mute }
                    }
                  >
                    {mod.label}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="flex items-center gap-2">
            {moduleParts.length > 0 && (
              <button
                onClick={() => openAssemblyViewer()}
                aria-label={currentModule.viewerButtonLabel}
                className="indra-btn flex items-center gap-1.5 h-9 px-3.5 rounded-full text-[13px] font-medium transition-colors hover:bg-black/5"
                style={{ background: T.fill, color: T.ink }}
              >
                <Box size={15} style={{ color: T.accent }} /> <span className="hidden sm:inline">{currentModule.viewerButtonLabel}</span>
              </button>
            )}
            {messages.length > 0 && (
              <button onClick={newChat} aria-label="New chat" className="indra-btn flex items-center gap-1.5 h-9 px-3 rounded-full text-[14px] font-medium transition-colors hover:bg-black/5" style={{ color: T.accent }}>
                <Plus size={16} /> <span className="hidden sm:inline">New chat</span>
              </button>
            )}
          </div>
        </header>

        <div className="relative z-[1] flex-1 overflow-y-auto">
          <div className="mx-auto w-full max-w-[720px] px-5 py-8 min-h-full flex flex-col">
            {messages.length === 0 ? (
              <div className="flex-1 flex flex-col items-center justify-center text-center py-10 indra-rise">
                <h2 className="text-[64px] md:text-[104px] leading-none font-semibold tracking-[-0.02em]">
                  INDRA
                </h2>
                <p className="mt-5 text-[17px] md:text-[19px] leading-relaxed max-w-[440px]" style={{ color: T.mute }}>
                  {currentModule.subtitle}
                </p>
                {moduleParts.length > 0 && (
                  <button
                    onClick={() => openAssemblyViewer()}
                    className="indra-btn mt-6 flex items-center gap-2 px-5 py-2.5 rounded-full text-[14px] font-medium text-white shadow-sm transition-transform active:scale-[0.98]"
                    style={{ background: T.accent }}
                  >
                    <Box size={16} /> {currentModule.heroButtonLabel}
                  </button>
                )}
              </div>
            ) : (
              <div className="space-y-8">
                {messages.map((msg) => (
                  <div key={msg.id} className={`indra-rise flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}>
                    {msg.role === "user" && (
                      <div className="max-w-[85%] px-4 py-2.5 rounded-[22px] text-[16px] leading-[1.45] whitespace-pre-wrap" style={{ background: T.fill }}>
                        {msg.text}
                      </div>
                    )}

                    {msg.role === "error" && (
                      <div className="flex items-start gap-3 max-w-[85%] text-[15px] leading-relaxed">
                        <AlertCircle size={18} className="mt-0.5 shrink-0" style={{ color: "#D70015" }} />
                        <div>
                          <p>{msg.text}</p>
                          {msg.retryText && (
                            <button onClick={() => sendMessage(msg.retryText!, true)} className="indra-btn mt-1 font-medium rounded" style={{ color: T.accent }}>
                              Try again
                            </button>
                          )}
                        </div>
                      </div>
                    )}

                    {msg.role === "bot" && (
                      <div className="w-full text-[16px] leading-[1.6]">
                        {renderTextWithCitations(msg)}

                        {msg.model_url && (
                          <button
                            onClick={() =>
                              msg.focus_parts
                                ? openAssemblyViewer(msg.focus_parts)
                                : handle3DModelLoad(msg.model_url!, msg.model_metadata, msg.highlight_meshes, msg.context_meshes)
                            }
                            className="indra-btn mt-4 w-full sm:w-auto flex items-center gap-3 pl-3 pr-5 py-2.5 rounded-2xl text-left transition-colors hover:bg-[#E8E8ED]"
                            style={{ background: T.fill }}
                          >
                            <span className="w-9 h-9 rounded-xl flex items-center justify-center bg-white" style={{ color: T.accent }}>
                              <Box size={18} />
                            </span>
                            <span>
                              <span className="block text-[15px] font-medium leading-tight">{msg.model_metadata?.name ?? "3D model"}</span>
                              <span className="block text-[13px]" style={{ color: T.mute }}>View in 3D</span>
                            </span>
                          </button>
                        )}

                        <div className="mt-3 -ml-2">
                          <button
                            onClick={() => copyText(msg.id, msg.text)}
                            aria-label="Copy answer"
                            className="indra-btn p-2 rounded-lg transition-colors hover:bg-black/5"
                            style={{ color: T.mute }}
                          >
                            {copied === msg.id ? <Check size={16} /> : <Copy size={16} />}
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                ))}

                {isThinking && (
                  <div className="flex items-center gap-1.5 h-6" role="status" aria-label={currentModule.thinkingText}>
                    {[0, 1, 2].map((i) => (
                      <span key={i} className="indra-dot w-2 h-2 rounded-full" style={{ background: T.mute, animation: `indraDot 1.2s ${i * 0.15}s infinite` }} />
                    ))}
                    <span className="ml-2 text-[14px]" style={{ color: T.mute }}>{currentModule.thinkingText}</span>
                  </div>
                )}
                <div ref={bottomRef} />
              </div>
            )}
          </div>
        </div>

        {/* Composer */}
        <div className="relative z-[1] shrink-0 px-5 pb-5 pt-2" style={{ paddingBottom: "max(1.25rem, env(safe-area-inset-bottom))" }}>
          <div className="mx-auto max-w-[720px]">
            <div
              className="flex items-end gap-2 pl-5 pr-2 py-2 rounded-[26px] bg-[#F2F2F7] transition-shadow focus-within:shadow-[0_0_0_3px_rgba(10,100,216,0.18)]"
              style={{ border: `1px solid ${T.line}` }}
            >
              <textarea
                ref={textareaRef}
                rows={1}
                value={input}
                onChange={(e) => setInput(e.target.value.slice(0, MAX_MESSAGE_LENGTH))}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                    e.preventDefault();
                    sendMessage(input);
                  }
                }}
                placeholder={currentModule.placeholder}
                aria-label="Message"
                className="flex-1 resize-none bg-transparent py-2 text-[16px] leading-6 focus:outline-none placeholder:text-[#6E6E73]"
              />
              <button
                onClick={() => sendMessage(input)}
                disabled={isThinking || !input.trim()}
                aria-label="Send"
                className="indra-btn shrink-0 w-9 h-9 rounded-full flex items-center justify-center text-white transition-all disabled:cursor-not-allowed"
                style={{ background: input.trim() && !isThinking ? T.accent : "#D1D1D6" }}
              >
                {isThinking ? <Loader2 size={16} className="animate-spin" /> : <ArrowUp size={18} strokeWidth={2.5} />}
              </button>
            </div>
            {input.length > MAX_MESSAGE_LENGTH * 0.8 && (
              <p className="mt-1.5 text-right text-[12px]" style={{ color: T.mute }}>{input.length} / {MAX_MESSAGE_LENGTH}</p>
            )}
          </div>
        </div>
      </main>

      {/* ── 3D VIEWER ── */}
      {hasViewer && (
        <section
          aria-label="3D viewer"
          className={`${is3DFullscreen ? "fixed inset-0 z-50" : "fixed inset-0 z-40 md:relative md:inset-auto md:z-auto md:w-1/2"} flex flex-col overflow-hidden indra-pop`}
          style={{ background: "linear-gradient(180deg,#F5F5F7 0%,#E9E9EE 100%)" }}
        >
          <div className="absolute top-0 inset-x-0 z-20 flex items-center justify-between p-4" style={{ paddingTop: "max(1rem, env(safe-area-inset-top))" }}>
            <button
              onClick={() => { setActiveModelUrl(null); setIsMultiPartAssembly(false); }}
              aria-label="Close 3D viewer"
              className="indra-btn indra-glass w-10 h-10 rounded-full flex items-center justify-center shadow-sm transition-colors hover:bg-white"
            >
              <X size={18} />
            </button>
            <button
              onClick={() => setIs3DFullscreen((f) => !f)}
              aria-label={is3DFullscreen ? "Exit full screen" : "Full screen"}
              className="indra-btn indra-glass hidden md:flex w-10 h-10 rounded-full items-center justify-center shadow-sm transition-colors hover:bg-white"
            >
              {is3DFullscreen ? <Minimize2 size={17} /> : <Maximize2 size={17} />}
            </button>
          </div>

          <div className="relative flex-1 w-full h-full">
            {isMultiPartAssembly ? (
              <ChassisViewer
                key={`${activeModuleId}-${viewerKey}`}
                parts={moduleParts}
                selected={isolatedParts}
                mode={isolationMode}
                handles={assemblyViewerRefs}
              />
            ) : (
              <model-viewer
                key={viewerKey}
                ref={modelViewerRef}
                src={activeModelUrl}
                alt={activeModelMetadata?.name ?? "3D model"}
                auto-rotate="true"
                auto-rotate-delay="3000"
                camera-controls="true"
                touch-action="pan-y"
                shadow-intensity="1"
                style={{ width: "100%", height: "100%", backgroundColor: "transparent", outline: "none" }}
              />
            )}
          </div>

          {isModelLoading && (
            <div className="absolute inset-0 z-10 flex items-center justify-center pointer-events-none" role="status">
              <div className="indra-glass flex items-center gap-2 px-4 py-2 rounded-full text-[14px] shadow-sm">
                <Loader2 size={16} className="animate-spin" />
                Loading model
              </div>
            </div>
          )}

          {activeModelMetadata && !isModelLoading && (
            <div className="absolute inset-x-0 bottom-0 z-20 p-4" style={{ paddingBottom: "max(1rem, env(safe-area-inset-bottom))" }}>
              <div className="indra-glass mx-auto max-w-[560px] rounded-[26px] shadow-[0_8px_32px_rgba(0,0,0,0.10)]" style={{ border: "1px solid rgba(255,255,255,.7)" }}>
                <button
                  onClick={() => setShowPanel((s) => !s)}
                  aria-expanded={showPanel}
                  className="indra-btn w-full flex items-center justify-between px-5 py-3.5 rounded-[26px] text-left"
                >
                  <span className="text-[16px] font-semibold tracking-tight truncate">
                    {isMultiPartAssembly && isolatedParts.length === 1
                      ? partLabel(isolatedParts[0])
                      : activeModelMetadata.name}
                  </span>
                  <ChevronDown size={18} className={`shrink-0 transition-transform ${showPanel ? "" : "-rotate-180"}`} style={{ color: T.mute }} />
                </button>

                {showPanel && (
                  <div className="px-5 pb-4">
                    {activeAssemblyDescription && (
                      <p className="mb-3 text-[13px] leading-relaxed" style={{ color: T.mute }}>
                        {activeAssemblyDescription}
                      </p>
                    )}

                    {highlightMeshes.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 max-h-32 overflow-y-auto">
                        <button
                          onClick={() => setIsolatedParts([])}
                          aria-pressed={isolatedParts.length === 0}
                          className="indra-btn px-3 h-7 rounded-full text-[12px] font-medium transition-colors"
                          style={isolatedParts.length === 0 ? { background: T.ink, color: "#fff" } : { background: "rgba(0,0,0,.06)" }}
                        >
                          All parts
                        </button>
                        {highlightMeshes.map((part) => {
                          const on = isolatedParts.includes(part);
                          return (
                            <button
                              key={part}
                              aria-pressed={on}
                              onClick={() =>
                                setIsolatedParts((p) => (p.includes(part) ? p.filter((x) => x !== part) : [part]))
                              }
                              className="indra-btn px-3 h-7 rounded-full text-[12px] font-medium transition-colors"
                              style={on ? { background: T.accent, color: "#fff" } : { background: "rgba(0,0,0,.06)" }}
                            >
                              {partLabel(part)}
                            </button>
                          );
                        })}
                      </div>
                    )}

                    <div className="mt-4 flex items-center justify-between gap-3">
                      <div role="group" aria-label="Surrounding parts" className="flex p-0.5 rounded-full" style={{ background: "rgba(0,0,0,.06)" }}>
                        {(["ghost", "hidden"] as IsolationMode[]).map((m) => (
                          <button
                            key={m}
                            onClick={() => setIsolationMode(m)}
                            aria-pressed={isolationMode === m}
                            className="indra-btn px-3 h-7 rounded-full text-[13px] font-medium transition-all"
                            style={isolationMode === m ? { background: "#fff", boxShadow: "0 1px 3px rgba(0,0,0,.12)" } : { color: T.mute }}
                          >
                            {m === "ghost" ? "Faded" : "Hidden"}
                          </button>
                        ))}
                      </div>
                      <div className="flex gap-1" style={{ color: T.mute }}>
                        <button
                          aria-label="Zoom out"
                          onClick={() => {
                            if (isMultiPartAssembly && moduleParts[0]) {
                              assemblyViewerRefs.current[moduleParts[0].name]?.zoom(-1);
                            } else {
                              modelViewerRef.current?.zoom(-1);
                            }
                          }}
                          className="indra-btn p-2 rounded-full transition-colors hover:bg-black/5"
                        >
                          <ZoomOut size={17} />
                        </button>
                        <button
                          aria-label="Zoom in"
                          onClick={() => {
                            if (isMultiPartAssembly && moduleParts[0]) {
                              assemblyViewerRefs.current[moduleParts[0].name]?.zoom(1);
                            } else {
                              modelViewerRef.current?.zoom(1);
                            }
                          }}
                          className="indra-btn p-2 rounded-full transition-colors hover:bg-black/5"
                        >
                          <ZoomIn size={17} />
                        </button>
                        <button
                          aria-label="Reset view"
                          onClick={() => setViewerKey((k) => k + 1)}
                          className="indra-btn p-2 rounded-full transition-colors hover:bg-black/5"
                        >
                          <RotateCw size={17} />
                        </button>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
