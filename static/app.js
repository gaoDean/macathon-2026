// ═══ STATE ═══
let stream = null, capturedImageData = null, facingMode = "environment";
let shoppingList = JSON.parse(localStorage.getItem("shoppingList") || "[]");
let dietaryProfile = JSON.parse(localStorage.getItem("dietaryProfile") || "[]");
let customAllergies = JSON.parse(localStorage.getItem("customAllergies") || "[]");
let budgetLimit = parseFloat(localStorage.getItem("budgetLimit") || "0");
let userNotes = localStorage.getItem("userNotes") || "";
let budget = parseFloat(localStorage.getItem("budget") || "0");
let voiceSpeed = parseFloat(localStorage.getItem("voiceSpeed") || "1.0");
let handsfreeMode = localStorage.getItem("handsfree") === "true";
let highContrast = localStorage.getItem("highContrast") === "true";
let conversationHistory = [];
let lastSpokenText = "";
const sessionId = "session_" + Date.now();
let isProcessing = false;

function getUserProfile() {
    const p = {};
    const allAllergies = [...new Set([...customAllergies, ...dietaryProfile.filter(d => d.includes('free')).map(d => d.replace('-free',''))])];
    if (allAllergies.length > 0) p.allergies = allAllergies;
    if (dietaryProfile.length > 0) p.dietary = dietaryProfile;
    if (budgetLimit > 0) p.budget_limit = budgetLimit;
    if (userNotes) p.notes = userNotes;
    return p;
}

// ═══ iOS AUDIO FEEDBACK (vibrate doesn't work on iOS Safari) ═══
let audioCtx = null;
function initAudio() {
    if (!audioCtx) {
        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (audioCtx.state === 'suspended') audioCtx.resume();
}
// Initialize on first touch (iOS autoplay policy)
document.addEventListener('touchstart', initAudio, { once: true });
document.addEventListener('click', initAudio, { once: true });

function haptic(type = 'tap') {
    // Try native vibration first (Android/etc), fall back to audio tone (iOS)
    const patterns = {
        tap: [30],
        success: [50, 30, 50],
        warning: [200, 100, 200, 100, 200],
        error: [100, 50, 100, 50, 100],
        focus: [30]
    };
    if (navigator.vibrate) {
        navigator.vibrate(patterns[type] || [30]);
    }
    // Always play audio tone on iOS (vibrate silently fails)
    if (!audioCtx) return;
    try {
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        gain.gain.value = 0.08; // Quiet — through earphone
        
        if (type === 'tap') {
            osc.frequency.value = 800;
            osc.type = 'sine';
            gain.gain.setValueAtTime(0.08, audioCtx.currentTime);
            gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.05);
            osc.start(); osc.stop(audioCtx.currentTime + 0.05);
        } else if (type === 'success') {
            osc.frequency.value = 523; // C5
            osc.type = 'sine';
            osc.frequency.setValueAtTime(523, audioCtx.currentTime);
            osc.frequency.setValueAtTime(659, audioCtx.currentTime + 0.1); // E5
            osc.frequency.setValueAtTime(784, audioCtx.currentTime + 0.2); // G5
            gain.gain.setValueAtTime(0.08, audioCtx.currentTime);
            gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.35);
            osc.start(); osc.stop(audioCtx.currentTime + 0.35);
        } else if (type === 'warning') {
            osc.frequency.value = 440;
            osc.type = 'square';
            gain.gain.setValueAtTime(0.06, audioCtx.currentTime);
            gain.gain.setValueAtTime(0.001, audioCtx.currentTime + 0.15);
            gain.gain.setValueAtTime(0.06, audioCtx.currentTime + 0.25);
            gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.4);
            osc.start(); osc.stop(audioCtx.currentTime + 0.4);
        } else if (type === 'error') {
            osc.frequency.value = 200;
            osc.type = 'sawtooth';
            gain.gain.setValueAtTime(0.06, audioCtx.currentTime);
            gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.3);
            osc.start(); osc.stop(audioCtx.currentTime + 0.3);
        } else if (type === 'focus') {
            osc.frequency.value = 1200;
            osc.type = 'sine';
            gain.gain.setValueAtTime(0.04, audioCtx.currentTime);
            gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.03);
            osc.start(); osc.stop(audioCtx.currentTime + 0.03);
        }
    } catch(e) {}
}

// Play a sound then speak its explanation
function playAndExplain(type, explanation) {
    haptic(type);
    setTimeout(() => announce(explanation, true), 500);
}

// Walk through all sounds with explanations
function learnAllSounds() {
    const sounds = [
        { type: 'tap', text: 'First, the tap sound. A short click you hear when pressing buttons.' },
        { type: 'success', text: 'Next, the success sound. An ascending chime when a photo is captured or scan completes.' },
        { type: 'warning', text: 'Next, the warning sound. A buzzing tone for allergen alerts or receipt overcharges.' },
        { type: 'error', text: 'Next, the error sound. A low tone when something goes wrong, like a blurry photo.' },
        { type: 'focus', text: 'Finally, the focus sound. A very quick tick when your camera is focused and ready. That\'s all 5 sounds. You can hear them again by saying learn sounds, or find them in Profile, Accessibility.' }
    ];
    let delay = 0;
    for (const s of sounds) {
        setTimeout(() => haptic(s.type), delay);
        setTimeout(() => announce(s.text, true), delay + 500);
        delay += 5000; // 5 seconds between each
    }
}

// ═══ ACCESSIBILITY ═══
function announce(text, alsoSpeak = true) {
    const el = document.getElementById("a11y");
    el.textContent = "";
    setTimeout(() => { el.textContent = text; }, 50);
    if (alsoSpeak) speak(text);
}

// ═══ TABS ═══
function switchTab(name) {
    document.querySelectorAll('.tab-btn').forEach(b => { b.classList.remove('active'); b.setAttribute('aria-selected','false'); });
    document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
    document.getElementById('tab' + name.charAt(0).toUpperCase() + name.slice(1)).classList.add('active');
    document.getElementById('tab' + name.charAt(0).toUpperCase() + name.slice(1)).setAttribute('aria-selected','true');
    document.getElementById('panel' + name.charAt(0).toUpperCase() + name.slice(1)).classList.add('active');
    // Sync swipe tab index
    const tabNames = ['camera', 'list', 'profile'];
    currentTabIdx = tabNames.indexOf(name);
    const labels = { camera: "Camera tab. Take photos and ask questions.", list: "Shopping list and budget tracker.", profile: "Your allergy and dietary profile." };
    announce(labels[name] || "", true);
}

// ═══ COLLAPSIBLE CARDS ═══
function toggleCard(header) {
    const card = header.closest('.card');
    card.classList.toggle('open');
    const isOpen = card.classList.contains('open');
    const title = header.textContent.trim();
    header.setAttribute('aria-expanded', isOpen);
    announce(isOpen ? `${title} expanded.` : `${title} collapsed.`);
}

// ═══ CAMERA ═══
let focusCheckInterval = null;
let lastFocusState = null;

function checkLiveFocus() {
    const v = document.getElementById("cameraPreview");
    if (!v.videoWidth || !v.srcObject || capturedImageData) {
        if (focusCheckInterval) { clearInterval(focusCheckInterval); focusCheckInterval = null; }
        return;
    }
    const c = document.createElement("canvas");
    const size = 200; // Small sample for speed
    c.width = size; c.height = size;
    c.getContext("2d").drawImage(v, 0, 0, size, size);
    const ctx = c.getContext("2d");
    const data = ctx.getImageData(0, 0, size, size).data;
    
    // Compute Laplacian variance for sharpness
    const grey = new Float32Array(size * size);
    for (let i = 0; i < size * size; i++) {
        const j = i * 4;
        grey[i] = (data[j] + data[j+1] + data[j+2]) / 3;
    }
    let lapSum = 0, lapCount = 0;
    for (let y = 1; y < size-1; y++) {
        for (let x = 1; x < size-1; x++) {
            const idx = y * size + x;
            const lap = grey[idx]*4 - grey[idx-1] - grey[idx+1] - grey[idx-size] - grey[idx+size];
            lapSum += lap * lap;
            lapCount++;
        }
    }
    const sharpness = lapCount > 0 ? lapSum / lapCount : 0;
    const isFocused = sharpness > 80;
    
    // Only announce when state changes
    if (isFocused && lastFocusState !== true) {
        lastFocusState = true;
        haptic("focus");
        setStatus("✅ Camera focused — ready!", "captured");
    } else if (!isFocused && lastFocusState !== false) {
        lastFocusState = false;
        setStatus("📷 Adjusting focus...", "ready");
    }
}

async function startCamera() {
    try {
        if (stream) stream.getTracks().forEach(t => t.stop());
        if (focusCheckInterval) { clearInterval(focusCheckInterval); focusCheckInterval = null; }
        stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode, width: { ideal: 1920 }, height: { ideal: 1440 } }, audio: false
        });
        const v = document.getElementById("cameraPreview");
        v.srcObject = stream; v.style.display = "block";
        document.getElementById("capturedImage").style.display = "none";
        document.getElementById("captureBtn").classList.remove("captured");
        capturedImageData = null;
        lastFocusState = null;
        setStatus("Point at a shelf", "ready");
        
        // Start live focus monitoring after camera settles
        setTimeout(() => {
            focusCheckInterval = setInterval(checkLiveFocus, 2000);
        }, 1500);
    } catch (e) {
        setStatus("Camera denied", "error");
        announce("Camera access denied. Allow camera in settings.");
    }
}

function capture() {
    const v = document.getElementById("cameraPreview");
    if (!v.videoWidth) return;
    
    // Stop focus monitoring
    if (focusCheckInterval) { clearInterval(focusCheckInterval); focusCheckInterval = null; }
    
    const c = document.createElement("canvas");
    c.width = v.videoWidth; c.height = v.videoHeight;
    c.getContext("2d").drawImage(v, 0, 0);
    
    // Quality check — warn if too dark, too bright, or blurry
    const issues = checkImageQuality(c);
    if (issues.length > 0) {
        announce(issues.join(" ") + " Photo taken anyway, but results may be less accurate.", true);
        haptic("error");
    }
    
    capturedImageData = c.toDataURL("image/jpeg", 0.92);
    const img = document.getElementById("capturedImage");
    img.src = capturedImageData; img.style.display = "block";
    v.style.display = "none";
    document.getElementById("captureBtn").classList.add("captured");
    setStatus("📸 Photo taken!", "captured");
    haptic("success");
    announce("Photo captured! Analyzing now...", true);
    // Focus the mic button so user can ask follow-up
    setTimeout(() => document.getElementById('micBtn').focus(), 300);
    // Auto-describe
    setTimeout(() => askQuestion("Describe what's on this shelf. List products with prices left to right. Mention any specials or discounts first."), 500);
}

function resetCapture() {
    capturedImageData = null; startCamera();
    document.getElementById("responseCard").classList.remove("visible");
    document.getElementById("allergenAlert").classList.remove("visible");
}

// Double-tap
let lastTap = 0;
document.getElementById("tapZone").addEventListener("click", () => {
    const now = Date.now();
    if (now - lastTap < 400) { capturedImageData ? resetCapture() : capture(); }
    lastTap = now;
});
document.getElementById("captureBtn").onclick = () => capturedImageData ? resetCapture() : capture();
document.getElementById("resetBtn").onclick = resetCapture;
document.getElementById("flipBtn").onclick = () => {
    facingMode = facingMode === "environment" ? "user" : "environment";
    const label = facingMode === "environment" ? "back" : "front";
    document.getElementById("flipBtn").setAttribute("aria-label", `Switch camera. Currently using ${label} camera.`);
    startCamera();
    haptic("tap");
    announce(`Switched to ${label} camera.`);
};

// Shake
let lastShake = 0;
if (window.DeviceMotionEvent) {
    if (typeof DeviceMotionEvent.requestPermission === 'function') {
        document.body.addEventListener('click', () => DeviceMotionEvent.requestPermission().catch(()=>{}), { once: true });
    }
    window.addEventListener('devicemotion', e => {
        const a = e.accelerationIncludingGravity; if (!a) return;
        const mag = Math.sqrt(a.x**2 + a.y**2 + a.z**2);
        const now = Date.now();
        if (mag > 25 && now - lastShake > 2000) { lastShake = now; if (!capturedImageData) { haptic("tap"); capture(); } }
    });
}

// ═══ STATUS ═══
function setStatus(text, type = "ready") {
    document.getElementById("statusText").textContent = text;
    const d = document.getElementById("statusDot");
    d.className = "status-dot";
    if (type === "thinking") d.classList.add("thinking");
    if (type === "speaking") d.classList.add("speaking");
    if (type === "error") d.classList.add("error");
}

// ═══ ASK QUESTION ═══
async function askQuestion(question) {
    if (isProcessing) return;
    if (!capturedImageData) { setStatus("Take a picture first!", "error"); announce("Take a picture first."); return; }
    if (!question.trim()) return;
    
    isProcessing = true;
    setStatus("🤔 Thinking...", "thinking");
    document.getElementById("loadingOverlay").classList.add("visible");
    announce("Analyzing your photo. Please wait.", false);
    haptic("tap");
    
    try {
        const resp = await fetch("/api/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                image: capturedImageData, question,
                session_id: sessionId,
                shopping_list: shoppingList,
                user_profile: getUserProfile()
            })
        });
        const data = await resp.json();
        if (data.error) { setStatus("Error", "error"); announce("Error processing your photo."); return; }
        
        document.getElementById("responseText").textContent = data.response;
        document.getElementById("responseMeta").textContent = `${data.model} · ${data.time_ms}ms · ${data.detections} objects`;
        const rc = document.getElementById("responseCard");
        rc.classList.add("visible");
        // Auto-scroll and focus to response
        rc.scrollIntoView({ behavior: 'smooth', block: 'center' });
        rc.setAttribute('tabindex', '-1');
        setTimeout(() => rc.focus(), 400);
        checkAllergens(data.response);
        haptic("success");
        setStatus("🔊 Speaking...", "speaking");
        speak(data.response);
        conversationHistory.push({ q: question, a: data.response, time: new Date().toLocaleTimeString() });
        renderHistory();
    } catch (e) {
        setStatus("Connection error", "error");
        announce("Connection error. Check Wi-Fi."); 
        haptic("error");
    } finally {
        document.getElementById("loadingOverlay").classList.remove("visible");
        isProcessing = false;
    }
}

// ═══ ALLERGEN CHECK ═══
const ALLERGEN_KEYWORDS = ["peanut","tree nut","almond","walnut","cashew","hazelnut","gluten","wheat","soy","dairy","milk","egg","shellfish","sesame","lupin","sulphite","mustard","celery","mollusc"];

function checkAllergens(text) {
    const lower = text.toLowerCase();
    const userAllergens = [...customAllergies, ...dietaryProfile.filter(d=>d.includes('free')).map(d=>d.replace('-free',''))];
    const allKw = [...new Set([...ALLERGEN_KEYWORDS, ...userAllergens])];
    const found = allKw.filter(a => lower.includes(a));
    const el = document.getElementById("allergenAlert");
    if (found.length > 0) {
        document.getElementById("allergenText").textContent = `⚠️ Possible allergens: ${found.join(", ")}. Ask me to read ingredients.`;
        el.classList.add("visible");
        haptic("warning");
        if ('speechSynthesis' in window) {
            const w = new SpeechSynthesisUtterance(`Allergen warning! ${found.join(" and ")} detected.`);
            w.rate = voiceSpeed; w.pitch = 1.2;
            window.speechSynthesis.speak(w);
        }
    } else { el.classList.remove("visible"); }
}

// ═══ VOICE INPUT ═══
const micBtn = document.getElementById("micBtn");
let recognition = null;

if ('webkitSpeechRecognition' in window || 'SpeechRecognition' in window) {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    recognition = new SR();
    recognition.continuous = false; recognition.interimResults = false; recognition.lang = "en-US";
    
    recognition.onresult = (e) => {
        const text = e.results[0][0].transcript;
        document.getElementById("textInput").value = text;
        micBtn.classList.remove("listening");
        setStatus(`🎤 "${text}"`, "ready");
        
        const lower = text.toLowerCase();
        // Voice commands
        if (lower.includes("scan barcode") || lower.includes("scan the barcode") || lower.includes("read barcode")) { scanBarcode(); return; }
        if (lower.includes("scan receipt") || lower.includes("scan my receipt") || lower.includes("read receipt")) { switchTab('list'); document.getElementById('receiptInput').click(); return; }
        if (lower.includes("repeat") || lower.includes("say that again") || lower.includes("say it again") || lower.includes("one more time") || lower.includes("again please")) {
            if (lastSpokenText) { speak(lastSpokenText); } else { announce("Nothing to repeat yet."); }
            return;
        }
        if (lower.includes("expiry") || lower.includes("expire") || lower.includes("best before") || lower.includes("use by") || lower.includes("expiration")) {
            if (capturedImageData) { askQuestion("Read the expiry date, best-before date, or use-by date on this product. Tell me if it is still within date."); }
            else { announce("Take a photo of the product first, then I can read the expiry date."); }
            return;
        }
        if (lower.includes("learn sound") || lower.includes("what are the sound") || lower.includes("explain sound")) {
            learnAllSounds();
            return;
        }
        if (lower.includes("help") || lower.includes("what can i say") || lower.includes("commands")) {
            announce("Here are voice commands you can use. " +
                "Take a picture, or capture. " +
                "Find milk, or where is the yoghurt. " +
                "What's on special. Which is best value. " +
                "Scan barcode. Scan receipt. " +
                "Expiry date, or when does this expire. " +
                "Repeat, or say that again. " +
                "Add milk to list. Add 4.50 to budget. " +
                "What's my total. " +
                "New picture or retake. " +
                "Or just ask any question about what you see.", true);
            return;
        }
        if (lower.includes("take a picture") || lower.includes("capture") || lower.includes("snap")) { if (!capturedImageData) capture(); return; }
        if (lower.includes("flip camera") || lower.includes("switch camera") || lower.includes("front camera") || lower.includes("back camera") || lower.includes("selfie")) {
            document.getElementById("flipBtn").click();
            return;
        }
        if (lower.includes("new picture") || lower.includes("retake")) { resetCapture(); return; }
        if (lower.includes("add") && lower.includes("to list")) {
            const item = lower.replace(/add|to list|to my list|please/gi,"").trim();
            if (item) { shoppingList.push(item); renderList(); announce(`Added ${item} to list.`); }
            return;
        }
        // Find product command — also adds to shopping list
        const findMatch = lower.match(/(?:find|where is|where's|locate|show me|which (?:one is|is)) (.+)/i);
        if (findMatch) {
            const product = findMatch[1].replace(/[?.!]/g, '').trim();
            // Add to shopping list if not already there
            if (product && !shoppingList.some(s => s.toLowerCase() === product.toLowerCase())) {
                shoppingList.push(product); renderList();
            }
            if (capturedImageData) {
                askQuestion(`Find "${product}" on this shelf. Tell me exactly where it is, its price, and if it's on special.`);
            } else {
                announce(`Added ${product} to your shopping list. Take a photo of a shelf and I'll look for it.`);
            }
            return;
        }
        // Budget commands
        const bm = lower.match(/add \$?(\d+\.?\d*) (?:to |to my )?budget/);
        if (bm) { budget += parseFloat(bm[1]); localStorage.setItem("budget",budget); updateBudgetDisplay(); announce(`Added $${parseFloat(bm[1]).toFixed(2)}. Total: $${budget.toFixed(2)}.`); return; }
        if (lower.includes("my total") || lower.includes("my budget") || lower.includes("how much")) { announce(`Running total: $${budget.toFixed(2)}.`); return; }
        if (lower.includes("reset budget") || lower.includes("clear budget")) { resetBudget(); return; }
        // Diet commands
        const dMap = {"vegan":"vegan","vegetarian":"vegetarian","nut":"nut-free","nuts":"nut-free","peanut":"nut-free","gluten":"gluten-free","wheat":"gluten-free","celiac":"gluten-free","dairy":"dairy-free","lactose":"dairy-free","milk":"dairy-free","halal":"halal","kosher":"kosher","sodium":"low-sodium","salt":"low-sodium","sugar":"sugar-free"};
        if (lower.includes("i'm ") || lower.includes("i am ") || lower.includes("allergic")) {
            let matched = false;
            for (const [kw, diet] of Object.entries(dMap)) {
                if (lower.includes(kw) && !dietaryProfile.includes(diet)) {
                    dietaryProfile.push(diet);
                    document.querySelectorAll('.tag').forEach(el => { if (el.dataset.diet === diet) el.classList.add('active'); });
                    localStorage.setItem("dietaryProfile", JSON.stringify(dietaryProfile));
                    announce(`Added ${diet} to your profile.`);
                    matched = true;
                }
            }
            if (matched) return;
        }
        askQuestion(text);
    };
    recognition.onerror = () => { micBtn.classList.remove("listening"); announce("Didn't catch that. Try again."); };
    recognition.onend = () => micBtn.classList.remove("listening");
}

micBtn.onclick = () => {
    if (recognition) {
        micBtn.classList.add("listening"); setStatus("🎤 Listening...", "ready");
        recognition.start(); haptic("tap");
    } else { announce("Voice not supported."); }
};

document.getElementById("textInput").addEventListener("keydown", e => {
    if (e.key === "Enter") { const t = e.target.value.trim(); if (t) { askQuestion(t); e.target.value = ""; } }
});

// ═══ TTS ═══
function speak(text) {
    if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel();
        lastSpokenText = text;
        const u = new SpeechSynthesisUtterance(text);
        u.rate = voiceSpeed; u.pitch = 1.0;
        u.onend = () => {
            setStatus("Ask another question", "captured");
            if (handsfreeMode && recognition && capturedImageData) {
                setTimeout(() => { micBtn.classList.add("listening"); setStatus("🎤 Listening...", "ready"); try { recognition.start(); } catch(e){} }, 800);
            }
        };
        window.speechSynthesis.speak(u);
    }
}
document.getElementById("speakBtn").onclick = () => { const t = document.getElementById("responseText").textContent; if (t) speak(t); };

// ═══ HANDS-FREE ═══
function toggleHandsfree() {
    handsfreeMode = !handsfreeMode;
    const t = document.getElementById("handsfreeToggle");
    t.classList.toggle("on", handsfreeMode); t.setAttribute("aria-checked", handsfreeMode);
    localStorage.setItem("handsfree", handsfreeMode);
    announce(handsfreeMode ? "Hands-free on. Auto-listening after answers." : "Hands-free off.");
}

// ═══ SHOPPING LIST ═══
function renderList() {
    const c = document.getElementById("shoppingItems");
    c.innerHTML = shoppingList.map((item, i) =>
        `<div class="shop-item" onclick="removeItem(${i})" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();removeItem(${i})}" role="button" tabindex="0" aria-label="${item}, press enter to remove">${item} <span class="rm" aria-hidden="true">✕</span></div>`
    ).join("");
    localStorage.setItem("shoppingList", JSON.stringify(shoppingList));
}
function addToList() {
    const input = document.getElementById("shoppingInput");
    const item = input.value.trim();
    if (item && !shoppingList.includes(item.toLowerCase())) {
        shoppingList.push(item.toLowerCase()); input.value = ""; renderList();
        announce(`Added ${item} to shopping list.`);
    }
}
function removeItem(i) { const item = shoppingList[i]; shoppingList.splice(i, 1); renderList(); announce(`Removed ${item}.`); }
function clearList() { shoppingList = []; renderList(); announce("List cleared."); }
document.getElementById("shoppingInput").addEventListener("keydown", e => { if (e.key === "Enter") addToList(); });

// ═══ BUDGET ═══
function updateBudgetDisplay() { document.getElementById("budgetTotal").textContent = "$" + budget.toFixed(2); }
function voiceBudgetAdd() {
    voiceInputTo(null, "How much? Say the price.", (text) => {
        const m = text.match(/(\d+\.?\d*)/);
        if (m) { budget += parseFloat(m[1]); localStorage.setItem("budget", budget); updateBudgetDisplay(); announce(`Added $${parseFloat(m[1]).toFixed(2)}. Total: $${budget.toFixed(2)}.`); }
        else { announce("Didn't catch a price."); }
    });
}
function resetBudget() { budget = 0; localStorage.setItem("budget","0"); updateBudgetDisplay(); announce("Budget reset."); }

// ═══ PROFILE: ALLERGIES ═══
function renderAllergyTags() {
    document.getElementById("allergyTags").innerHTML = customAllergies.map((a,i) =>
        `<button class="tag allergy" onclick="removeAllergy(${i})" aria-label="${a}, tap to remove">🚨 ${a} ✕</button>`
    ).join("");
}
function addAllergy() {
    const input = document.getElementById("allergyInput");
    input.value.split(",").map(s=>s.trim().toLowerCase()).filter(s=>s).forEach(item => {
        if (!customAllergies.includes(item)) customAllergies.push(item);
    });
    input.value = ""; localStorage.setItem("customAllergies", JSON.stringify(customAllergies));
    renderAllergyTags(); announce(`Allergies updated. AI will watch for: ${customAllergies.join(", ")}.`);
}
function removeAllergy(i) { const r = customAllergies[i]; customAllergies.splice(i,1); localStorage.setItem("customAllergies",JSON.stringify(customAllergies)); renderAllergyTags(); announce(`Removed ${r}.`); }
document.getElementById("allergyInput").addEventListener("keydown", e => { if (e.key === "Enter") addAllergy(); });
function voiceAddAllergy() { voiceInputTo("allergyInput", "Say your allergy.", () => addAllergy()); }

// ═══ PROFILE: DIETARY ═══
function toggleDiet(el) {
    const d = el.dataset.diet; el.classList.toggle("active");
    const isActive = el.classList.contains("active");
    el.setAttribute("aria-pressed", isActive);
    if (isActive) { if (!dietaryProfile.includes(d)) dietaryProfile.push(d); }
    else { dietaryProfile = dietaryProfile.filter(x => x !== d); }
    localStorage.setItem("dietaryProfile", JSON.stringify(dietaryProfile));
    announce(`${d} ${isActive ? "selected" : "removed"}.`, false);
    haptic("tap");
}
function restoreDietTags() { document.querySelectorAll(".tag[data-diet]").forEach(el => { const active = dietaryProfile.includes(el.dataset.diet); if (active) el.classList.add("active"); el.setAttribute("aria-pressed", active); }); }

// ═══ PROFILE: BUDGET LIMIT ═══
function saveBudgetLimit() {
    budgetLimit = parseFloat(document.getElementById("budgetLimitInput").value) || 0;
    localStorage.setItem("budgetLimit", budgetLimit);
    announce(budgetLimit > 0 ? `Limit: $${budgetLimit.toFixed(2)} per item.` : "Limit cleared.");
}
function voiceSetBudget() { voiceInputTo("budgetLimitInput", "Say your max price per item.", () => saveBudgetLimit()); }

// ═══ PROFILE: NOTES ═══
function saveNotes() { userNotes = document.getElementById("notesInput").value.trim(); localStorage.setItem("userNotes", userNotes); announce(userNotes ? `Saved: ${userNotes}` : "Notes cleared."); }
function voiceSetNotes() { voiceInputTo("notesInput", "Tell me your preferences.", () => saveNotes()); }

// ═══ VOICE-TO-FIELD HELPER ═══
function voiceInputTo(inputId, promptText, callback) {
    if (!('webkitSpeechRecognition' in window || 'SpeechRecognition' in window)) { announce("Voice not supported."); return; }
    announce(promptText, true);
    const r = new (window.SpeechRecognition || window.webkitSpeechRecognition)();
    r.continuous = false; r.interimResults = false; r.lang = "en-US";
    r.onresult = (e) => {
        const text = e.results[0][0].transcript;
        if (inputId) document.getElementById(inputId).value = text;
        announce(`Got it: "${text}".`);
        if (callback) setTimeout(() => callback(text), 400);
    };
    r.onerror = () => announce("Didn't catch that.");
    setTimeout(() => r.start(), 1500);
}

// ═══ SETTINGS ═══
function updateSpeed(v) { voiceSpeed = parseFloat(v); document.getElementById("speedLabel").textContent = voiceSpeed.toFixed(1)+"×"; localStorage.setItem("voiceSpeed",voiceSpeed); }
function toggleContrast() {
    highContrast = !highContrast;
    document.body.classList.toggle("high-contrast", highContrast);
    const t = document.getElementById("contrastToggle");
    t.classList.toggle("on", highContrast); t.setAttribute("aria-checked", highContrast);
    localStorage.setItem("highContrast", highContrast);
    announce(highContrast ? "High contrast on." : "High contrast off.");
}

// ═══ HISTORY ═══
function renderHistory() {
    const c = document.getElementById("historyList");
    if (!conversationHistory.length) { c.innerHTML = '<div style="font-size:13px;color:var(--text-dim)">Questions & answers appear here.</div>'; return; }
    c.innerHTML = conversationHistory.slice().reverse().map(h =>
        `<div style="padding:8px 0;border-bottom:1px solid rgba(255,255,255,0.04);">
            <div style="font-size:13px;color:var(--accent);font-weight:500;">🗣️ ${h.q} <span style="font-size:11px;color:var(--text-dim)">${h.time}</span></div>
            <div style="font-size:13px;color:var(--text-dim);margin-top:3px;">${h.a.length > 120 ? h.a.slice(0,120)+'…' : h.a}</div>
        </div>`
    ).join("");
}

// ═══ IMAGE QUALITY CHECK ═══
function checkImageQuality(canvas) {
    const ctx = canvas.getContext("2d"), data = ctx.getImageData(0,0,canvas.width,canvas.height).data;
    let bright = 0; const n = Math.min(data.length/4,10000), step = Math.floor(data.length/4/n);
    for (let i=0;i<data.length;i+=step*4) bright += (data[i]+data[i+1]+data[i+2])/3;
    const avg = bright/n, issues = [];
    if (avg < 40) issues.push("Too dark. Move to brighter area.");
    if (avg > 230) issues.push("Too bright. Move from direct light.");
    
    // Blur detection using Laplacian-like variance (edge contrast)
    const w = canvas.width, h = canvas.height;
    const grey = new Float32Array(n);
    for (let i=0;i<n;i++) { const j=i*step*4; grey[i] = (data[j]+data[j+1]+data[j+2])/3; }
    let lapSum = 0, lapCount = 0;
    const gw = Math.floor(Math.sqrt(n));
    for (let i=1;i<gw-1;i++) {
        for (let j=1;j<gw-1;j++) {
            const idx = i*gw+j;
            if (idx >= n || idx-gw < 0 || idx+gw >= n) continue;
            const lap = grey[idx]*4 - grey[idx-1] - grey[idx+1] - grey[idx-gw] - grey[idx+gw];
            lapSum += lap*lap;
            lapCount++;
        }
    }
    const sharpness = lapCount > 0 ? lapSum/lapCount : 999;
    if (sharpness < 50) issues.push("Image looks blurry. Hold steady and try again.");
    
    return issues;
}

// ═══ HELP ═══
function showHelp() {
    document.getElementById("helpOverlay").classList.add("visible");
    announce("Welcome to ShelfSight, your grocery shopping assistant. I'll describe what's on the shelf and answer your questions through your earphone. Let me walk you through.", true);
}
function closeHelp() {
    document.getElementById("helpOverlay").classList.remove("visible");
    localStorage.setItem("helpSeen","true");
    announce("Ready! Point your camera at a supermarket shelf and double-tap to capture.");
}

// ═══ FIND PRODUCT (voice-driven) ═══
function voiceFindProduct() {
    if (!capturedImageData) { announce("Take a photo first, then I'll find a product for you."); return; }
    voiceInputTo(null, "What product are you looking for?", (text) => {
        if (text && text.trim()) {
            askQuestion(`Find "${text.trim()}" on this shelf. Tell me exactly where it is, its price, and if it's on special.`);
        }
    });
}

// ═══ RECEIPT SCANNER ═══
async function processReceipt(input) {
    const file = input.files && input.files[0];
    if (!file) return;
    
    announce("Reading your receipt... This may take a moment.", true);
    haptic("tap");
    document.getElementById("loadingOverlay").classList.add("visible");
    document.getElementById("loadingText").textContent = "Reading receipt...";
    
    // Read file as base64
    const reader = new FileReader();
    reader.onload = async function(e) {
        const imageData = e.target.result;
        
        try {
            const resp = await fetch("/api/receipt", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    image: imageData,
                    shopping_list: shoppingList
                })
            });
            const data = await resp.json();
            
            if (data.error) {
                announce(data.error);
                haptic("error");
                return;
            }
            
            const items = data.items || [];
            const total = data.calculated_total || 0;
            
            // Auto-add to budget
            if (total > 0) {
                budget += total;
                localStorage.setItem("budget", budget);
                updateBudgetDisplay();
            }
            
            // Build spoken summary
            let speech = `Receipt from ${data.store || 'store'}. `;
            speech += `${items.length} items, total $${total.toFixed(2)}. `;
            
            // Overcharge check
            if (data.total_mismatch) {
                speech += `WARNING! The items add up to $${data.calculated_total.toFixed(2)} but the receipt says $${data.total.toFixed(2)}. Difference of $${Math.abs(data.mismatch_amount).toFixed(2)}. `;
                haptic("warning");
            }
            
            // Shopping list check
            if (data.shopping_list_found && data.shopping_list_found.length > 0) {
                speech += `Found from your list: ${data.shopping_list_found.join(", ")}. `;
            }
            if (data.shopping_list_missing && data.shopping_list_missing.length > 0) {
                speech += `Missing from receipt: ${data.shopping_list_missing.join(", ")}. `;
            }
            
            speech += `Added $${total.toFixed(2)} to your running budget total.`;
            
            // Display results
            const resultsDiv = document.getElementById("receiptResults");
            const contentDiv = document.getElementById("receiptContent");
            
            let html = `<div style="font-weight:600;font-size:16px;margin-bottom:8px;">📍 ${data.store || 'Store'} ${data.date ? '— ' + data.date : ''}</div>`;
            
            // Overcharge warning
            if (data.total_mismatch) {
                html += `<div style="background:#dc2626;color:white;padding:8px 12px;border-radius:8px;margin-bottom:8px;font-weight:600;">
                    ⚠️ OVERCHARGE DETECTED: Items total $${data.calculated_total.toFixed(2)} but receipt says $${data.total.toFixed(2)} (difference: $${Math.abs(data.mismatch_amount).toFixed(2)})
                </div>`;
            }
            
            // Items list
            html += `<div style="border-top:1px solid rgba(255,255,255,0.1);padding-top:8px;">`;
            for (const item of items) {
                const price = (item.price * (item.qty || 1)).toFixed(2);
                const isDiscount = item.price < 0;
                html += `<div style="display:flex;justify-content:space-between;padding:4px 0;${isDiscount ? 'color:#22c55e;' : ''}">
                    <span>${item.qty > 1 ? item.qty + '× ' : ''}${item.name}</span>
                    <span style="font-weight:500;">$${price}</span>
                </div>`;
            }
            html += `</div>`;
            
            // Total
            html += `<div style="border-top:2px solid var(--accent);margin-top:8px;padding-top:8px;display:flex;justify-content:space-between;font-weight:700;font-size:16px;">
                <span>Total</span><span>$${total.toFixed(2)}</span>
            </div>`;
            
            // Shopping list check
            if (data.shopping_list_missing && data.shopping_list_missing.length > 0) {
                html += `<div style="margin-top:8px;padding:8px;background:rgba(245,158,11,0.15);border-radius:8px;color:#f59e0b;">
                    📝 Missing from your list: ${data.shopping_list_missing.join(", ")}
                </div>`;
            }
            
            html += `<div style="margin-top:6px;font-size:12px;color:var(--text-dim);">✅ Added $${total.toFixed(2)} to budget · ${data.model} · ${data.time_ms}ms</div>`;
            
            contentDiv.innerHTML = html;
            resultsDiv.style.display = "block";
            resultsDiv.scrollIntoView({ behavior: 'smooth', block: 'center' });
            
            speak(speech);
            setStatus("🧾 Receipt scanned", "captured");
            
        } catch (e) {
            announce("Failed to read receipt. Try again with a clearer photo.");
            haptic("error");
        } finally {
            document.getElementById("loadingOverlay").classList.remove("visible");
            input.value = ""; // Reset file input
        }
    };
    reader.readAsDataURL(file);
}

// ═══ SCAN BARCODE ═══
async function scanBarcode() {
    // Auto-capture if no image yet
    if (!capturedImageData) {
        const v = document.getElementById("cameraView");
        if (!v.srcObject) { announce("Camera not ready. Please wait."); return; }
        const c = document.createElement("canvas");
        c.width = v.videoWidth; c.height = v.videoHeight;
        c.getContext("2d").drawImage(v, 0, 0);
        capturedImageData = c.toDataURL("image/jpeg", 0.95);
    }
    
    announce("Scanning barcode... Hold steady.", true);
    haptic("tap");
    document.getElementById("loadingOverlay").classList.add("visible");
    document.getElementById("loadingText").textContent = "Scanning barcode...";
    
    try {
        const resp = await fetch("/api/barcode", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                image: capturedImageData,
                user_profile: getUserProfile()
            })
        });
        const data = await resp.json();
        
        if (data.error) {
            announce(data.error + (data.suggestion ? " " + data.suggestion : ""));
            haptic("error");
            return;
        }
        
        if (data.products && data.products.length > 0) {
            const p = data.products[0];
            const nutriScoreMap = { A: "excellent", B: "good", C: "average", D: "poor", E: "bad" };
            
            // Build spoken response
            let speech = `${p.name} by ${p.brand}. `;
            
            // Allergen warnings first
            if (p.user_warnings && p.user_warnings.length > 0) {
                speech += `WARNING! Contains allergens you're sensitive to: ${p.user_warnings.join(", ")}. `;
                haptic("warning");
            } else if (p.allergens && p.allergens.length > 0) {
                speech += `Contains: ${p.allergens.join(", ")}. `;
            }
            if (p.traces && p.traces.length > 0) {
                speech += `May also contain: ${p.traces.join(", ")}. `;
            }
            
            // Nutri-Score
            speech += `Nutri-Score ${p.nutriscore}, which is ${nutriScoreMap[p.nutriscore] || "unknown"}. `;
            if (p.nova) speech += `NOVA group ${p.nova}${p.nova >= 4 ? ", ultra-processed" : ""}. `;
            
            // Nutrition
            const n = p.nutrition_per_100g;
            speech += `Per 100 grams: ${n.energy_kcal} calories, ${n.fat} grams fat, ${n.sugars} grams sugar, ${n.protein} grams protein.`;
            
            // Display in card
            const card = document.getElementById("barcodeResultCard");
            const content = document.getElementById("barcodeResultContent");
            let html = `<strong>${p.name}</strong> — ${p.brand}<br>`;
            
            if (p.user_warnings && p.user_warnings.length > 0) {
                html += `<div style="background:#dc2626;color:white;padding:8px 12px;border-radius:8px;margin:8px 0;font-weight:600;">⚠️ YOUR ALLERGENS: ${p.user_warnings.join(", ")}</div>`;
            }
            if (p.allergens.length > 0) {
                html += `<div style="color:#f59e0b;">🚨 Allergens: ${p.allergens.join(", ")}</div>`;
            }
            if (p.traces.length > 0) {
                html += `<div style="color:#fb923c;">⚠️ May contain: ${p.traces.join(", ")}</div>`;
            }
            
            html += `<div style="margin-top:6px;">📊 Nutri-Score: <strong style="font-size:20px;color:${
                {A:'#22c55e',B:'#84cc16',C:'#eab308',D:'#f97316',E:'#ef4444'}[p.nutriscore] || 'var(--text)'
            }">${p.nutriscore}</strong> · NOVA: ${p.nova}${p.nova >= 4 ? ' (ultra-processed)' : ''}</div>`;
            
            html += `<div style="margin-top:4px;font-size:13px;color:var(--text-dim);">Per 100g: ${n.energy_kcal}kcal · Fat ${n.fat}g · Sugar ${n.sugars}g · Salt ${n.salt}g · Protein ${n.protein}g</div>`;
            
            content.innerHTML = html;
            card.classList.add("visible");
            card.scrollIntoView({ behavior: 'smooth', block: 'center' });
            
            speak(speech);
            setStatus("📊 Product scanned", "captured");
        }
    } catch (e) {
        announce("Failed to scan barcode. Check your connection.");
        haptic("error");
    } finally {
        document.getElementById("loadingOverlay").classList.remove("visible");
    }
}

// ═══ INIT ═══
startCamera();
renderList();
restoreDietTags();
renderAllergyTags();
updateBudgetDisplay();
renderHistory();
// Restore settings
if (handsfreeMode) { document.getElementById("handsfreeToggle").classList.add("on"); document.getElementById("handsfreeToggle").setAttribute("aria-checked","true"); }
if (highContrast) { document.body.classList.add("high-contrast"); document.getElementById("contrastToggle").classList.add("on"); document.getElementById("contrastToggle").setAttribute("aria-checked","true"); }
document.getElementById("speedSlider").value = voiceSpeed;
document.getElementById("speedLabel").textContent = voiceSpeed.toFixed(1)+"×";
if (budgetLimit > 0) document.getElementById("budgetLimitInput").value = budgetLimit;
if (userNotes) document.getElementById("notesInput").value = userNotes;

// Welcome
if (!localStorage.getItem("helpSeen")) { setTimeout(showHelp, 1500); }
else { setTimeout(() => announce("ShelfSight ready. Point at a shelf, double-tap to capture. Say help for all voice commands.", true), 1000); }

// ═══ ACCESSIBILITY: Tap response to stop speaking ═══
document.getElementById("responseCard").addEventListener("click", (e) => {
    if (e.target.tagName !== 'BUTTON' && 'speechSynthesis' in window && window.speechSynthesis.speaking) {
        window.speechSynthesis.cancel();
        setStatus("Speech stopped", "captured");
        announce("Stopped.", false);
    }
});

// ═══ ACCESSIBILITY: Swipe left/right between tabs ═══
let touchStartX = 0, touchStartY = 0;
const tabs = ['camera', 'list', 'profile'];
let currentTabIdx = 0;

document.addEventListener('touchstart', (e) => {
    touchStartX = e.touches[0].clientX;
    touchStartY = e.touches[0].clientY;
}, { passive: true });

document.addEventListener('touchend', (e) => {
    const dx = e.changedTouches[0].clientX - touchStartX;
    const dy = e.changedTouches[0].clientY - touchStartY;
    // Only trigger if horizontal swipe > 80px and more horizontal than vertical
    if (Math.abs(dx) > 80 && Math.abs(dx) > Math.abs(dy) * 1.5) {
        if (dx < 0 && currentTabIdx < tabs.length - 1) {
            currentTabIdx++;
            switchTab(tabs[currentTabIdx]);
        } else if (dx > 0 && currentTabIdx > 0) {
            currentTabIdx--;
            switchTab(tabs[currentTabIdx]);
        }
    }
}, { passive: true });

// Arrow key navigation for tabs (WAI-ARIA tabs pattern)
document.querySelector('.tab-bar').addEventListener('keydown', (e) => {
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        e.preventDefault();
        if (e.key === 'ArrowRight' && currentTabIdx < tabs.length - 1) currentTabIdx++;
        else if (e.key === 'ArrowLeft' && currentTabIdx > 0) currentTabIdx--;
        switchTab(tabs[currentTabIdx]);
        document.getElementById('tab' + tabs[currentTabIdx].charAt(0).toUpperCase() + tabs[currentTabIdx].slice(1)).focus();
    }
});

// ═══ ACCESSIBILITY: Triple-tap for status ═══
let tapTimes = [];
document.addEventListener('click', () => {
    const now = Date.now();
    tapTimes.push(now);
    tapTimes = tapTimes.filter(t => now - t < 800);
    if (tapTimes.length >= 3) {
        tapTimes = [];
        const status = capturedImageData ? "Photo captured." : "No photo yet.";
        const listStatus = shoppingList.length > 0 ? ` Shopping list: ${shoppingList.join(", ")}.` : "";
        const budgetStatus = budget > 0 ? ` Budget: $${budget.toFixed(2)}.` : "";
        announce(`${status}${listStatus}${budgetStatus} On ${tabs[currentTabIdx]} tab.`, true);
    }
});
</script>
