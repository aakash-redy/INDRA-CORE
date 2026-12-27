import { useEffect, useRef, useState, type MutableRefObject } from "react";
import { createClient } from "@supabase/supabase-js";
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

const env = (import.meta as any).env;
const supabase = createClient(env.VITE_SUPABASE_URL, env.VITE_SUPABASE_ANON_KEY);

export interface AssemblyPart {
  name: string;
  label: string;
  model_url: string;
  description: string;
}

export async function loadChassisParts(): Promise<AssemblyPart[]> {
  const { data, error } = await supabase
    .from("fb_models")
    .select("name,file_url,description")
    .eq("category", "chassis");
  if (error) console.error("fb_models:", error.message);
  return (data ?? []).map((row) => ({
    name: row.name,
    label: row.name.replace(/_/g, " ").replace(/\b\w/g, (c: string) => c.toUpperCase()),
    model_url: row.file_url,
    description: row.description ?? "",
  }));
}

export async function loadModuleParts(moduleId: string): Promise<AssemblyPart[]> {
  const { data, error } = await supabase
    .from("module_cad_components")
    .select("component_name,model_url,description")
    .eq("module_id", moduleId);
  if (error) console.error("module_cad_components:", error.message);
  return (data ?? []).map((row) => ({
    name: row.component_name,
    label: row.component_name.replace(/_/g, " ").replace(/\b\w/g, (c: string) => c.toUpperCase()),
    model_url: row.model_url,
    description: row.description ?? "",
  }));
}

interface Props {
  parts: { name: string; model_url: string }[];
  selected: string[];
  mode: "ghost" | "hidden";
  handles: MutableRefObject<Record<string, any>>;
}

export default function ChassisViewer({ parts, selected, mode, handles }: Props) {
  const mount = useRef<HTMLDivElement>(null);
  const models = useRef(new Map<string, THREE.Object3D>());
  const [loaded, setLoaded] = useState(0);
  const [failed, setFailed] = useState(0);

  useEffect(() => {
    if (!parts.length) return;
    const el = mount.current!;
    let dead = false;
    setLoaded(0);
    setFailed(0);
    models.current.clear();

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment()).texture;
    const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 1000);
    const controls = new OrbitControls(camera, renderer.domElement);
    const group = new THREE.Group();
    scene.add(group);

    const resize = () => {
      const { clientWidth: w, clientHeight: h } = el;
      if (!w || !h) return;
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(el);
    resize();

    const frame = () => {
      const s = new THREE.Box3().setFromObject(group).getBoundingSphere(new THREE.Sphere());
      if (s.radius <= 0) return;
      const d = s.radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) / Math.min(1, camera.aspect);
      camera.position.copy(s.center).add(new THREE.Vector3(1, 0.6, 1).setLength(d));
      camera.near = d / 100;
      camera.far = d * 10;
      camera.updateProjectionMatrix();
      controls.target.copy(s.center);
      controls.update();
    };

    // Lets your existing zoom and reset buttons work
    handles.current = {
      [parts[0].name]: {
        zoom: (step: number) => {
          camera.position.sub(controls.target).multiplyScalar(step > 0 ? 0.85 : 1.18).add(controls.target);
          controls.update();
        },
        resetTurntableRotation: frame,
        addEventListener() {},
        removeEventListener() {},
      },
    };

    const loader = new GLTFLoader();
    Promise.all(parts.map(async (part) => {
      try {
        const { scene: model } = await loader.loadAsync(part.model_url);
        if (dead) return;
        model.traverse((o: any) => { if (o.isMesh) o.userData.original = o.material; });
        models.current.set(part.name, model);
        group.add(model);
        const box = new THREE.Box3().setFromObject(model);
        console.log(part.name, "center:", box.getCenter(new THREE.Vector3()), "size:", box.getSize(new THREE.Vector3()));
        const PART_OFFSETS: Record<string, [number, number, number]> = {
  crank_shaft: [-0.036, -1.489, 0.203],
};

const offset = PART_OFFSETS[part.name];
if (offset) model.position.set(...offset);
        setLoaded((n) => n + 1);
      } catch (e) {
        console.error(part.name, e);
        if (!dead) setFailed((n) => n + 1);
      }
    })).then(() => { if (!dead) frame(); });

    renderer.setAnimationLoop(() => renderer.render(scene, camera));

    return () => {
      dead = true;
      handles.current = {};
      observer.disconnect();
      controls.dispose();
      renderer.setAnimationLoop(null);
      group.traverse((o: any) => {
        if (!o.isMesh) return;
        o.geometry.dispose();
        [o.userData.original].flat().forEach((m: any) => m.dispose());
      });
      pmrem.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
    };
  }, [parts, handles]);

  useEffect(() => {
    const blue = new THREE.MeshStandardMaterial({ color: 0x3b82f6, transparent: true, opacity: 0.25, depthWrite: false });
    models.current.forEach((model, name) => {
      const focused = !selected.length || selected.includes(name);
      model.visible = focused || mode === "ghost";
      model.traverse((o: any) => { if (o.isMesh) o.material = focused ? o.userData.original : blue; });
    });
    return () => blue.dispose();
  }, [selected, mode, loaded]);

  return (
    <div ref={mount} className="absolute inset-0">
      {loaded < parts.length && (
        <p role="status" className="absolute top-20 inset-x-0 text-center text-sm">
          {failed ? `${failed} parts failed to load` : `Loading ${loaded}/${parts.length}`}
        </p>
      )}
    </div>
  );
}
