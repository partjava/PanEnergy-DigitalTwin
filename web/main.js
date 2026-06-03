import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';

// --- System Configuration & State ---
const CONFIG = {
    numNodes: 118, // Simulating IEEE 118
    gridSize: 200,
    hexRadius: 4,
    colors: {
        elec: 0x00f3ff,
        heat: 0xff5500,
        gas: 0x00ff55,
        default: 0x4fc3f7,
        highlight: 0xffffff
    }
};

const state = {
    isHexMode: false,
    currentUser: 'front', // 'front' or 'back'
    lastInteractedNodeId: null,
    lastInteractionTime: 0,
    conflictWindowMs: 5000, // Make it 5 seconds so it's easy to simulate manually
    hoveredNode: null,
    selectedNode: null,
    isSplitMode: false,
    isFrozen: false
};

// --- DOM Elements ---
const canvasContainer = document.getElementById('canvas-container');
const btnToggleSplit = document.getElementById('toggle-split-btn');
const btnToggleAnim = document.getElementById('toggle-anim-btn');
const btnToggleRender = document.getElementById('toggle-render-btn');
const btnUserFront = document.getElementById('btn-user-front');
const btnUserBack = document.getElementById('btn-user-back');
const logContainer = document.getElementById('interaction-log');
const conflictAlert = document.getElementById('conflict-alert');
const renderModeText = document.getElementById('render-mode-text');
const activationRateText = document.getElementById('activation-rate');
const powerConsumptionText = document.getElementById('power-consumption');
const tooltip = document.getElementById('node-tooltip');
const ttName = document.getElementById('tt-name');
const ttType = document.getElementById('tt-type');
const ttLoad = document.getElementById('tt-load');

// --- Three.js Setup ---
const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2(0x05050f, 0.005);

const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 1, 1000);
camera.position.set(0, 80, 200);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(window.devicePixelRatio);
canvasContainer.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.05;
controls.maxDistance = 500;
controls.minDistance = 20;

// --- Post-Processing (Bloom for Neon Effect) ---
const renderScene = new RenderPass(scene, camera);
const bloomPass = new UnrealBloomPass(new THREE.Vector2(window.innerWidth, window.innerHeight), 1.5, 0.4, 0.85);
bloomPass.threshold = 0;
bloomPass.strength = 1.2;
bloomPass.radius = 0.5;

const composer = new EffectComposer(renderer);
composer.addPass(renderScene);
composer.addPass(bloomPass);

// --- Data Generation (VPP Network) ---
const nodes = [];
const edges = [];
const nodeMeshes = new THREE.Group();
const edgeMeshes = new THREE.Group();
const physicalArchGroup = new THREE.Group(); // New group for pillars and screen

scene.add(nodeMeshes);
scene.add(edgeMeshes);
scene.add(physicalArchGroup);

// --- Dual-Pillar Physical Architecture (Figure 2-1 from Paper) ---
const pillarMaterial = new THREE.MeshStandardMaterial({
    color: 0x1a1a2e,
    metalness: 0.8,
    roughness: 0.2,
    emissive: 0x0a0a2a,
    emissiveIntensity: 0.5
});

// Left Pillar (主控立柱 A)
const pillarGeo = new THREE.CylinderGeometry(15, 15, 200, 32);
const leftPillar = new THREE.Mesh(pillarGeo, pillarMaterial);
leftPillar.position.set(-150, 0, 0);
physicalArchGroup.add(leftPillar);

// Right Pillar (从控立柱 B)
const rightPillar = new THREE.Mesh(pillarGeo, pillarMaterial);
rightPillar.position.set(150, 0, 0);
physicalArchGroup.add(rightPillar);

// Central Holographic Screen (中央显示融合层)
const screenWidth = 260; // Space between (-150+15) and (150-15)
const screenHeight = 160;
const screenGeo = new THREE.PlaneGeometry(screenWidth, screenHeight);

// Create a canvas texture for the screen to act like a terminal/browser
const screenCanvas = document.createElement('canvas');
screenCanvas.width = 1024;
screenCanvas.height = 1024;
const screenCtx = screenCanvas.getContext('2d');
const screenTexture = new THREE.CanvasTexture(screenCanvas);
screenTexture.minFilter = THREE.LinearFilter;
screenTexture.colorSpace = THREE.SRGBColorSpace;

const screenMaterial = new THREE.MeshBasicMaterial({
    map: screenTexture,
    transparent: true,
    opacity: 0.8,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending
});
const centralScreen = new THREE.Mesh(screenGeo, screenMaterial);
centralScreen.position.set(0, 0, 0);
physicalArchGroup.add(centralScreen);

// Function to update the screen canvas content
let screenLines = [
    "VPP INIT OK",
    "ESTABLISHING SPATIAL TOPOLOGY...",
    "SYNCING SENSORS: 118 NODES ACTIVE",
    "ST-GCN CONFLICT DETECTOR: LISTENING..."
];
function updateScreenCanvas() {
    screenCtx.fillStyle = 'rgba(10, 15, 30, 0.9)'; // Dark transparent bg
    screenCtx.fillRect(0, 0, screenCanvas.width, screenCanvas.height);

    // Grid overlay
    screenCtx.strokeStyle = 'rgba(0, 243, 255, 0.1)';
    screenCtx.lineWidth = 2;
    for (let i = 0; i < 1024; i += 64) {
        screenCtx.beginPath(); screenCtx.moveTo(i, 0); screenCtx.lineTo(i, 1024); screenCtx.stroke();
        screenCtx.beginPath(); screenCtx.moveTo(0, i); screenCtx.lineTo(1024, i); screenCtx.stroke();
    }

    // Border and Header
    screenCtx.strokeStyle = 'rgba(0, 243, 255, 0.8)';
    screenCtx.lineWidth = 10;
    screenCtx.strokeRect(20, 20, 984, 984);

    screenCtx.fillStyle = 'rgba(0, 243, 255, 0.2)';
    screenCtx.fillRect(20, 20, 984, 80);

    screenCtx.fillStyle = '#0a0a0a';
    screenCtx.font = 'bold 40px Consolas, monospace';
    screenCtx.fillText('PAN-ENERGY DT - HOLOGRAPHIC TERMINAL', 50, 75);

    // Dynamic Data Lines
    screenCtx.fillStyle = '#00f3ff';
    screenCtx.font = '30px Consolas, monospace';
    let y = 160;
    screenLines.forEach(line => {
        screenCtx.fillText(`> ${line}`, 50, y);
        y += 50;
    });

    // Real-time metrics
    screenCtx.fillStyle = '#00ff55';
    let timeStr = new Date().toISOString().split('T')[1].slice(0, 12);
    screenCtx.fillText(`SYS_TIME: ${timeStr} | LATENCY: 18.6ms`, 50, 950);

    screenTexture.needsUpdate = true;
}
setInterval(() => {
    // Add random data feed
    if (Math.random() > 0.7) {
        const h = Math.floor(Math.random() * 100);
        screenLines.push(`[NODE_${Math.floor(Math.random() * 118)}] LOAD_UPDATE: ${h}%`);
        if (screenLines.length > 13) screenLines.shift();
    }
    updateScreenCanvas();
}, 200);
updateScreenCanvas();


// Generate Nodes
const typeDistribution = ['elec', 'elec', 'elec', 'heat', 'gas'];
for (let i = 0; i < CONFIG.numNodes; i++) {
    // Distribute in a cylinder-like topology but chaotic
    const angle = Math.random() * Math.PI * 2;
    const radius = 20 + Math.random() * 80;
    const height = (Math.random() - 0.5) * 100;

    nodes.push({
        id: i,
        pos: new THREE.Vector3(Math.cos(angle) * radius, height, Math.sin(angle) * radius),
        type: typeDistribution[Math.floor(Math.random() * typeDistribution.length)],
        load: Math.floor(20 + Math.random() * 80)
    });
}

// Generate Edges (Barabasi-Albert style preferential attachment for realistic network)
for (let i = 1; i < CONFIG.numNodes; i++) {
    const numConnections = Math.floor(Math.random() * 3) + 1;
    for (let j = 0; j < numConnections; j++) {
        const target = Math.floor(Math.random() * i);
        edges.push({ source: i, target: target });
    }
}

// --- Visualizing Dense Network (Base Mode) ---
const sphereGeo = new THREE.SphereGeometry(2, 16, 16);
const nodeObjects = []; // To easily fetch for raycasting

nodes.forEach(n => {
    const mat = new THREE.MeshBasicMaterial({
        color: CONFIG.colors[n.type],
        transparent: true,
        opacity: 0.9
    });
    const mesh = new THREE.Mesh(sphereGeo, mat);
    mesh.position.copy(n.pos);
    mesh.userData = n; // Store data for interaction
    nodeMeshes.add(mesh);
    nodeObjects.push(mesh);
});

const lineMat = new THREE.LineBasicMaterial({ color: 0x4fc3f7, transparent: true, opacity: 0.2 });
edges.forEach(e => {
    const p1 = nodes[e.source].pos;
    const p2 = nodes[e.target].pos;
    const points = [p1, p2];
    const geo = new THREE.BufferGeometry().setFromPoints(points);
    const line = new THREE.Line(geo, lineMat);
    edgeMeshes.add(line);
});

// Animated particles along edges
const particlesGeo = new THREE.BufferGeometry();
const particlesPos = new Float32Array(edges.length * 3);
edges.forEach((e, i) => {
    particlesPos[i * 3] = nodes[e.source].pos.x;
    particlesPos[i * 3 + 1] = nodes[e.source].pos.y;
    particlesPos[i * 3 + 2] = nodes[e.source].pos.z;
});
particlesGeo.setAttribute('position', new THREE.BufferAttribute(particlesPos, 3));
const particlesMat = new THREE.PointsMaterial({ color: 0xffffff, size: 2, transparent: true, opacity: 0.8 });
const particleSystem = new THREE.Points(particlesGeo, particlesMat);
scene.add(particleSystem);


// --- Hexagonal Voxel Sparse Rendering (Paper Focus) ---
// Pre-calculate a 3D grid of hexagons that cover the space, but only show those near the network.
const hexGroup = new THREE.Group();
hexGroup.visible = false;
scene.add(hexGroup);

// Use InstancedMesh for performance
const hexShape = new THREE.Shape();
for (let i = 0; i < 6; i++) {
    const angle = (Math.PI / 3) * i;
    const hx = Math.cos(angle) * CONFIG.hexRadius;
    const hy = Math.sin(angle) * CONFIG.hexRadius;
    if (i === 0) hexShape.moveTo(hx, hy);
    else hexShape.lineTo(hx, hy);
}
hexShape.lineTo(Math.cos(0) * CONFIG.hexRadius, Math.sin(0) * CONFIG.hexRadius);

const extrudeSettings = { depth: 2, bevelEnabled: false };
const hexGeo = new THREE.ExtrudeGeometry(hexShape, extrudeSettings);
// Center geometry
hexGeo.translate(0, 0, -1);
// Rotate so it faces the camera better
hexGeo.rotateX(Math.PI / 2);

const hexMat = new THREE.MeshBasicMaterial({ color: 0x00f3ff, transparent: true, opacity: 0.8, wireframe: true });
const dummy = new THREE.Object3D();

// To avoid generating millions, we only generate hexes literally ON the nodes and sampling the edges.
// This mimics the GAN's sparse mapping output.
const activeHexPositions = [];
const hexColors = [];

nodes.forEach(n => {
    activeHexPositions.push(n.pos.clone());
    hexColors.push(new THREE.Color(CONFIG.colors[n.type]));
});

// Sample points along edges
edges.forEach(e => {
    const p1 = nodes[e.source].pos;
    const p2 = nodes[e.target].pos;
    const dist = p1.distanceTo(p2);
    const steps = Math.floor(dist / (CONFIG.hexRadius * 2.5));
    const cColor = new THREE.Color(CONFIG.colors.default);

    for (let i = 1; i < steps; i++) {
        const t = i / steps;
        const pt = new THREE.Vector3().lerpVectors(p1, p2, t);
        // Add some noise to mimic GAN's volumetric output
        pt.x += (Math.random() - 0.5) * 5;
        pt.y += (Math.random() - 0.5) * 5;
        pt.z += (Math.random() - 0.5) * 5;
        activeHexPositions.push(pt);
        hexColors.push(cColor);
    }
});

const hexMesh = new THREE.InstancedMesh(hexGeo, hexMat, activeHexPositions.length);
activeHexPositions.forEach((pos, i) => {
    dummy.position.copy(pos);
    dummy.updateMatrix();
    hexMesh.setMatrixAt(i, dummy.matrix);
    hexMesh.setColorAt(i, hexColors[i]);
});
hexMesh.instanceMatrix.needsUpdate = true;
if (hexMesh.instanceColor) hexMesh.instanceColor.needsUpdate = true;
hexGroup.add(hexMesh);

// --- Interaction (Raycaster & ST-GCN Simulation) ---
const raycaster = new THREE.Raycaster();
const mouse = new THREE.Vector2();

function updateLog(msg, typeClass) {
    const div = document.createElement('div');
    div.className = 'log-entry ' + typeClass;
    const time = new Date().toISOString().split('T')[1].slice(0, 12);
    div.innerText = `[${time}] ${msg}`;
    logContainer.appendChild(div);
    logContainer.scrollTop = logContainer.scrollHeight;
}

window.addEventListener('mousemove', (e) => {
    mouse.x = (e.clientX / window.innerWidth) * 2 - 1;
    mouse.y = -(e.clientY / window.innerHeight) * 2 + 1;

    // Tooltip logic
    if (!controls.state && !state.isHexMode) { // Don't raycast while rotating/dragging or in hex mode just for visual demo
        raycaster.setFromCamera(mouse, camera);
        const intersects = raycaster.intersectObjects(nodeObjects);

        if (intersects.length > 0) {
            const node = intersects[0].object.userData;
            if (state.hoveredNode !== node.id) {
                state.hoveredNode = node.id;
                intersects[0].object.scale.set(1.5, 1.5, 1.5);

                tooltip.classList.remove('hidden');
                ttName.innerText = `Node_VPP_${node.id}`;
                ttType.innerText = node.type.toUpperCase();
                ttType.style.color = '#' + CONFIG.colors[node.type].toString(16).padStart(6, '0');
                ttLoad.innerText = `${node.load}%`;
            }
            tooltip.style.left = e.clientX + 15 + 'px';
            tooltip.style.top = e.clientY + 15 + 'px';
        } else {
            if (state.hoveredNode !== null) {
                // Reset scale
                nodeObjects[state.hoveredNode].scale.set(1, 1, 1);
                state.hoveredNode = null;
                tooltip.classList.add('hidden');
            }
        }
    }
});

window.addEventListener('click', (e) => {
    // Only allow interaction if we hit a node and not the UI
    if (e.target.tagName !== 'CANVAS') return;

    raycaster.setFromCamera(mouse, camera);
    const intersects = raycaster.intersectObjects(nodeObjects);

    if (intersects.length > 0) {
        const node = intersects[0].object.userData;
        const now = Date.now();

        updateLog(`[${state.currentUser.toUpperCase()} USER] 尝试调度储备节点 #${node.id}...`, state.currentUser);

        // --- ST-GCN Conflict Resolution Logic Simulation ---
        if (state.lastInteractedNodeId === node.id && state.currentUser !== state.lastInteractionUser) {
            const deltaT = now - state.lastInteractionTime;
            if (deltaT < state.conflictWindowMs) {
                // Conflict Detcted!
                updateLog(`[ST-GCN] 告警：节点#${node.id}存在高并发访问冲突 (ΔT=${deltaT}ms)！`, 'conflict');
                updateLog(`[ST-GCN] 已剥夺 ${state.currentUser.toUpperCase()} 指令，维持 ${state.lastInteractionUser.toUpperCase()} 状态。`, 'sys');

                conflictAlert.classList.remove('hidden');
                intersects[0].object.material.color.setHex(0xff0000); // Flash red
                setTimeout(() => {
                    conflictAlert.classList.add('hidden');
                    intersects[0].object.material.color.setHex(CONFIG.colors[node.type]);
                }, 3000);

                return; // Action blocked
            }
        }

        // Success Action
        state.lastInteractedNodeId = node.id;
        state.lastInteractionUser = state.currentUser;
        state.lastInteractionTime = now;

        intersects[0].object.material.color.setHex(CONFIG.colors.highlight);
        setTimeout(() => {
            if (intersects[0]) intersects[0].object.material.color.setHex(CONFIG.colors[node.type]);
        }, 500);

        updateLog(`系统已接受指令，节点#${node.id} 参数下发成功。延迟: 18.6ms`, 'sys');
    }
});

// --- UI Event Listeners ---
btnToggleSplit.addEventListener('click', () => {
    state.isSplitMode = !state.isSplitMode;
    if (state.isSplitMode) {
        btnToggleSplit.innerText = "关闭对比模式 (Exit Split)";
        btnToggleSplit.style.backgroundColor = "rgba(255, 85, 0, 0.2)";
        btnToggleRender.style.display = 'none'; // hide single toggle
        
        // Show both
        nodeMeshes.visible = true;
        edgeMeshes.visible = true;
        particleSystem.visible = true;
        hexGroup.visible = true;
        
        // Offset to left and right
        nodeMeshes.position.x = -80;
        edgeMeshes.position.x = -80;
        particleSystem.position.x = -80;
        
        hexGroup.position.x = 80;
        
        renderModeText.innerText = "左右对比视图 (Dense vs Hex)";
        activationRateText.innerText = "左: 100% | 右: 22.4%";
        powerConsumptionText.innerText = "直观能耗比对";
        
        updateLog('进入对比模式，左侧为全量密集渲染，右侧为Hex-GAN稀疏渲染。', 'sys');
    } else {
        btnToggleSplit.innerText = "开启左右对比模式 (Split View)";
        btnToggleSplit.style.backgroundColor = "transparent";
        btnToggleRender.style.display = 'block';
        
        // Reset X offset
        nodeMeshes.position.x = 0;
        edgeMeshes.position.x = 0;
        particleSystem.position.x = 0;
        hexGroup.position.x = 0;
        
        // Reset visibility based on current hex mode
        if (state.isHexMode) {
            nodeMeshes.visible = false;
            edgeMeshes.visible = false;
            particleSystem.visible = false;
            hexGroup.visible = true;
            renderModeText.innerText = "六边形稀疏映射 (Hex-GAN)";
            activationRateText.innerText = "22.4%";
            powerConsumptionText.innerText = "~0.53kW (下降77.6%)";
        } else {
            nodeMeshes.visible = true;
            edgeMeshes.visible = true;
            particleSystem.visible = true;
            hexGroup.visible = false;
            renderModeText.innerText = "全空间密集渲染";
            activationRateText.innerText = "100.0%";
            powerConsumptionText.innerText = "~2.4kW (基准)";
        }
    }
});

btnToggleAnim.addEventListener('click', () => {
    state.isFrozen = !state.isFrozen;
    if (state.isFrozen) {
        btnToggleAnim.innerText = "恢复场景动画 (Play)";
        btnToggleAnim.style.backgroundColor = "rgba(0, 243, 255, 0.2)";
    } else {
        btnToggleAnim.innerText = "冻结场景动画 (Freeze)";
        btnToggleAnim.style.backgroundColor = "transparent";
    }
});

btnToggleRender.addEventListener('click', () => {
    state.isHexMode = !state.isHexMode;

    if (state.isHexMode) {
        nodeMeshes.visible = false;
        edgeMeshes.visible = false;
        particleSystem.visible = false;
        hexGroup.visible = true;

        renderModeText.innerText = "六边形稀疏映射 (Hex-GAN)";
        activationRateText.innerText = "22.4%";
        activationRateText.classList.add('highlight');
        powerConsumptionText.innerText = "~0.53kW (下降77.6%)";
        powerConsumptionText.style.color = '#00ff55';

        updateLog('正在重构三维空间光场映射... 启用Hex-GAN稀疏矩阵。', 'sys');
    } else {
        nodeMeshes.visible = true;
        edgeMeshes.visible = true;
        particleSystem.visible = true;
        hexGroup.visible = false;

        renderModeText.innerText = "全空间密集渲染";
        activationRateText.innerText = "100.0%";
        activationRateText.classList.remove('highlight');
        powerConsumptionText.innerText = "~2.4kW (基准)";
        powerConsumptionText.style.color = '#fff';

        updateLog('正在切换至密集渲染模式... 功耗恢复基准。', 'sys');
    }
});

btnUserFront.addEventListener('click', () => {
    state.currentUser = 'front';
    btnUserFront.classList.add('active');
    btnUserBack.classList.remove('active');
    document.documentElement.style.setProperty('--glass-border', 'rgba(0, 243, 255, 0.2)');
    updateLog('切换物理交互边界 => 正面光幕感应层 (Z < -0.1)', 'sys');
});

btnUserBack.addEventListener('click', () => {
    state.currentUser = 'back';
    btnUserBack.classList.add('active');
    btnUserFront.classList.remove('active');
    document.documentElement.style.setProperty('--glass-border', 'rgba(255, 85, 0, 0.2)');
    updateLog('切换物理交互边界 => 背面光幕感应层 (Z > 0.05)', 'sys');
});

window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    composer.setSize(window.innerWidth, window.innerHeight);
});

// --- Animation Loop ---
// Also add some lights so the pillars are visible
const ambientLight = new THREE.AmbientLight(0x404040, 2); // soft white light
scene.add(ambientLight);
const pointLight = new THREE.PointLight(0x00f3ff, 50000, 500);
pointLight.position.set(0, 50, 100);
scene.add(pointLight);

const clock = new THREE.Clock();
function animate() {
    requestAnimationFrame(animate);

    controls.update();

    if (!state.isFrozen) {
        // Animate network structure slightly
        const time = clock.getElapsedTime();
        nodeMeshes.position.y = Math.sin(time * 0.5) * 5;
        edgeMeshes.position.y = Math.sin(time * 0.5) * 5;
        hexGroup.position.y = Math.sin(time * 0.5) * 5;
        particleSystem.position.y = Math.sin(time * 0.5) * 5;
        nodeMeshes.rotation.y += 0.001;
        edgeMeshes.rotation.y += 0.001;
        hexGroup.rotation.y += 0.001;
        particleSystem.rotation.y += 0.001;

        // Animate particles along edges
        if (!state.isHexMode || state.isSplitMode) {
            const positions = particleSystem.geometry.attributes.position.array;
            for (let i = 0; i < edges.length; i++) {
                const e = edges[i];
                const p1 = nodes[e.source].pos;
                const p2 = nodes[e.target].pos;

                // Simple logic: interpolate between p1 and p2 based on time + offset
                const t = (time * 0.5 + i * 0.1) % 1;

                positions[i * 3] = p1.x + (p2.x - p1.x) * t;
                positions[i * 3 + 1] = p1.y + (p2.y - p1.y) * t;
                positions[i * 3 + 2] = p1.z + (p2.z - p1.z) * t;
            }
            particleSystem.geometry.attributes.position.needsUpdate = true;
        }
    }

    composer.render();
}

animate();
