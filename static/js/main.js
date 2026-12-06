// Global State
let currentUser = null;
let activeScanViewMode = 'heatmap'; // 'heatmap', 'prep', 'orig'
let currentPrediction = null;
let categoryChart = null;

const CLASS_CONFIG = {
    'glioma': { label: 'Glioma Tumour', color: '#ef4444', badge: 'badge-danger' },
    'meningioma': { label: 'Meningioma Tumour', color: '#f59e0b', badge: 'badge-warning' },
    'pituitary': { label: 'Pituitary Tumour', color: '#8b5cf6', badge: 'badge-info' },
    'notumor': { label: 'No Tumour (Normal)', color: '#10b981', badge: 'badge-success' }
};

document.addEventListener('DOMContentLoaded', () => {
    checkAuthStatus();
    setupDropzone();
    loadAnalyticsData();
});

// ================= TAB SWITCHING =================
function switchTab(tabId) {
    document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
    document.querySelectorAll('.nav-link').forEach(el => el.classList.remove('active'));

    const targetTab = document.getElementById(`tab-${tabId}`);
    const targetNav = document.getElementById(`nav-${tabId}`);

    if (targetTab) targetTab.classList.add('active');
    if (targetNav) targetNav.classList.add('active');

    if (tabId === 'history') loadHistoryData();
    if (tabId === 'analytics') loadAnalyticsData();
    if (tabId === 'admin') loadAdminData();
}

// ================= AUTHENTICATION =================
async function checkAuthStatus() {
    try {
        const res = await fetch('/api/auth/me');
        const data = await res.json();
        
        if (data.authenticated) {
            currentUser = data.user;
            document.getElementById('user-display-name').innerText = currentUser.full_name;
            document.getElementById('user-display-role').innerText = currentUser.role.toUpperCase();
            document.getElementById('user-avatar-initial').innerText = currentUser.full_name.charAt(0).toUpperCase();
            document.getElementById('btn-auth-action').innerText = 'Logout';
            document.getElementById('btn-auth-action').onclick = handleLogout;

            if (currentUser.role === 'admin') {
                document.getElementById('nav-admin').style.display = 'flex';
            } else {
                document.getElementById('nav-admin').style.display = 'none';
            }
        } else {
            currentUser = null;
            document.getElementById('user-display-name').innerText = 'Guest Doctor';
            document.getElementById('user-display-role').innerText = 'Unauthenticated';
            document.getElementById('user-avatar-initial').innerText = 'G';
            document.getElementById('btn-auth-action').innerText = 'Sign In';
            document.getElementById('btn-auth-action').onclick = openAuthModal;
            document.getElementById('nav-admin').style.display = 'none';
        }
    } catch (err) {
        console.error("Auth status error:", err);
    }
}

function openAuthModal(isRegister = false) {
    const modal = document.getElementById('auth-modal');
    document.getElementById('auth-error-msg').style.display = 'none';
    
    if (isRegister) {
        document.getElementById('auth-modal-title').innerText = 'Register New Doctor Account';
        document.getElementById('group-fullname').style.display = 'block';
        document.getElementById('group-email').style.display = 'block';
        document.getElementById('group-role').style.display = 'block';
        document.getElementById('auth-submit-btn').innerText = 'Create Account';
        document.getElementById('auth-form').dataset.mode = 'register';
    } else {
        document.getElementById('auth-modal-title').innerText = 'Doctor & Admin Sign In';
        document.getElementById('group-fullname').style.display = 'none';
        document.getElementById('group-email').style.display = 'none';
        document.getElementById('group-role').style.display = 'none';
        document.getElementById('auth-submit-btn').innerText = 'Sign In';
        document.getElementById('auth-form').dataset.mode = 'login';
    }

    modal.classList.add('active');
}

function openRegisterModal() {
    openAuthModal(true);
}

function closeAuthModal() {
    document.getElementById('auth-modal').classList.remove('active');
}

async function handleAuthSubmit(e) {
    e.preventDefault();
    const form = e.target;
    const mode = form.dataset.mode || 'login';
    const errBox = document.getElementById('auth-error-msg');
    errBox.style.display = 'none';

    const payload = {
        username: document.getElementById('auth_username').value,
        password: document.getElementById('auth_password').value
    };

    if (mode === 'register') {
        payload.full_name = document.getElementById('auth_fullname').value;
        payload.email = document.getElementById('auth_email').value;
        payload.role = document.getElementById('auth_role').value;
    }

    const endpoint = mode === 'register' ? '/api/auth/register' : '/api/auth/login';

    try {
        const res = await fetch(endpoint, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const data = await res.json();

        if (res.ok) {
            closeAuthModal();
            checkAuthStatus();
            if (mode === 'register') alert('Account created successfully!');
        } else {
            errBox.innerText = data.error || 'Authentication failed.';
            errBox.style.display = 'block';
        }
    } catch (err) {
        errBox.innerText = 'Server connection error.';
        errBox.style.display = 'block';
    }
}

async function handleLogout() {
    await fetch('/api/auth/logout', { method: 'POST' });
    checkAuthStatus();
    switchTab('scan');
}

// ================= DROPZONE & SAMPLE SELECTOR =================
function setupDropzone() {
    const zone = document.getElementById('upload-dropzone');
    if (!zone) return;

    ['dragenter', 'dragover'].forEach(name => {
        zone.addEventListener(name, (e) => {
            e.preventDefault();
            zone.classList.add('dragover');
        });
    });

    ['dragleave', 'drop'].forEach(name => {
        zone.addEventListener(name, (e) => {
            e.preventDefault();
            zone.classList.remove('dragover');
        });
    });

    zone.addEventListener('drop', (e) => {
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            document.getElementById('mri-file-input').files = files;
            handleFileSelect(document.getElementById('mri-file-input'));
        }
    });
}

function handleFileSelect(input) {
    if (input.files && input.files[0]) {
        const file = input.files[0];
        document.getElementById('selected-file-name').innerText = `Selected: ${file.name}`;
        document.getElementById('selected-sample-name').value = '';
        
        // Clear sample selection highlights
        document.querySelectorAll('.sample-btn').forEach(btn => btn.style.borderColor = 'var(--border-color)');
    }
}

function loadSampleScan(sampleName) {
    document.getElementById('selected-sample-name').value = sampleName;
    document.getElementById('mri-file-input').value = '';
    document.getElementById('selected-file-name').innerText = `Selected Sample: ${sampleName.toUpperCase()} MRI Scan`;

    // Generate random patient ID & sample name
    document.getElementById('patient_id').value = `PAT-SMP-${Math.floor(1000 + Math.random() * 9000)}`;
    document.getElementById('patient_name').value = `Sample Case (${sampleName.toUpperCase()})`;

    // Highlight button
    document.querySelectorAll('.sample-btn').forEach(btn => {
        btn.style.borderColor = btn.innerText.toLowerCase().includes(sampleName) ? 'var(--primary)' : 'var(--border-color)';
    });
}

// ================= SCAN ANALYSIS INFERENCE =================
async function handleScanSubmit(e) {
    e.preventDefault();

    const fileInput = document.getElementById('mri-file-input');
    const sampleName = document.getElementById('selected-sample-name').value;

    if (!fileInput.files[0] && !sampleName) {
        alert('Please upload an MRI image file or select a preloaded sample scan.');
        return;
    }

    const btn = document.getElementById('btn-run-inference');
    btn.disabled = true;
    btn.innerHTML = '<span>⏳</span> Processing OpenCV Filters & Neural Network...';

    const formData = new FormData();
    if (fileInput.files[0]) {
        formData.append('mri_image', fileInput.files[0]);
    }
    formData.append('sample_name', sampleName);
    formData.append('patient_id', document.getElementById('patient_id').value);
    formData.append('patient_name', document.getElementById('patient_name').value);
    formData.append('patient_age', document.getElementById('patient_age').value);
    formData.append('patient_gender', document.getElementById('patient_gender').value);
    formData.append('doctor_notes', document.getElementById('doctor_notes').value);

    try {
        const res = await fetch('/api/predict', {
            method: 'POST',
            body: formData
        });
        const data = await res.json();

        if (res.ok && data.success) {
            currentPrediction = data.prediction;
            displayPredictionResults(data.prediction);
        } else {
            alert(`Analysis Error: ${data.error || 'Failed to process scan.'}`);
        }
    } catch (err) {
        alert(`Server connection failed: ${err.message}`);
    } finally {
        btn.disabled = false;
        btn.innerHTML = '<span>⚡</span> Run Neural Network Diagnosis';
    }
}

function displayPredictionResults(pred) {
    document.getElementById('result-empty-state').style.display = 'none';
    document.getElementById('result-active-state').style.display = 'block';
    document.getElementById('result-card').style.opacity = '1';

    const statusBadge = document.getElementById('result-status-badge');
    const bannerBox = document.getElementById('result-banner-box');
    
    if (pred.is_tumour) {
        statusBadge.className = 'badge badge-danger';
        statusBadge.innerText = 'Tumour Detected';
        bannerBox.className = 'result-banner result-tumour';
    } else {
        statusBadge.className = 'badge badge-success';
        statusBadge.innerText = 'Normal Scan';
        bannerBox.className = 'result-banner result-normal';
    }

    document.getElementById('res-class-label').innerText = pred.class_label;
    document.getElementById('res-patient-sub').innerText = `Patient: ${pred.patient_name} (${pred.patient_id})`;
    document.getElementById('res-confidence-val').innerText = `${pred.confidence_percent}%`;

    // Set Image View Mode
    activeScanViewMode = 'heatmap';
    updateScanDisplayImage();

    // Render Probability Bars
    const container = document.getElementById('probability-bars-container');
    container.innerHTML = '';

    const sortedClasses = ['glioma', 'meningioma', 'pituitary', 'notumor'];
    sortedClasses.forEach(cls => {
        const prob = pred.probabilities[cls] || 0;
        const percent = (prob * 100).toFixed(1);
        const config = CLASS_CONFIG[cls] || { label: cls, color: '#0ea5e9' };
        const isPredicted = (cls === pred.predicted_class);

        const itemHtml = `
            <div class="prob-item">
                <div class="prob-meta">
                    <span>${config.label} ${isPredicted ? '<strong style="color: var(--primary);">[PREDICTED]</strong>' : ''}</span>
                    <span>${percent}%</span>
                </div>
                <div class="progress-bar-bg">
                    <div class="progress-bar-fill ${isPredicted ? 'highlight' : ''}" style="width: ${percent}%;"></div>
                </div>
            </div>
        `;
        container.insertAdjacentHTML('beforeend', itemHtml);
    });

    // Report Link
    document.getElementById('btn-download-report').href = `/report/${pred.id}`;
}

function toggleScanView(mode) {
    activeScanViewMode = mode;
    document.querySelectorAll('.toggle-btn').forEach(btn => btn.classList.remove('active'));
    document.getElementById(`btn-view-${mode}`).classList.add('active');
    updateScanDisplayImage();
}

function updateScanDisplayImage() {
    if (!currentPrediction) return;
    const imgEl = document.getElementById('scan-view-img');

    if (activeScanViewMode === 'heatmap') {
        imgEl.src = currentPrediction.heatmap_url;
    } else if (activeScanViewMode === 'prep') {
        imgEl.src = currentPrediction.preprocessed_url;
    } else {
        imgEl.src = currentPrediction.image_url;
    }
}

// ================= HISTORY TABLE =================
async function loadHistoryData() {
    const q = document.getElementById('history-search-input').value;
    const cls = document.getElementById('history-class-filter').value;
    const tbody = document.getElementById('history-table-body');

    try {
        const res = await fetch(`/api/history?q=${encodeURIComponent(q)}&class=${encodeURIComponent(cls)}`);
        const data = await res.json();
        
        tbody.innerHTML = '';
        if (data.history.length === 0) {
            tbody.innerHTML = '<tr><td colspan="7" style="text-align: center; color: var(--text-muted); padding: 30px;">No patient scan records found.</td></tr>';
            return;
        }

        data.history.forEach(item => {
            const config = CLASS_CONFIG[item.predicted_class] || { badge: 'badge-info', label: item.predicted_class };
            const row = `
                <tr>
                    <td><strong>${item.patient_id}</strong></td>
                    <td>${item.patient_name}</td>
                    <td>${item.patient_age || 'N/A'} / ${item.patient_gender || 'N/A'}</td>
                    <td><span class="badge ${config.badge}">${item.class_label}</span></td>
                    <td><strong>${item.confidence_percent}%</strong></td>
                    <td style="color: var(--text-muted); font-size: 13px;">${item.created_at}</td>
                    <td style="text-align: right;">
                        <a href="/report/${item.id}" target="_blank" class="btn btn-secondary btn-sm" title="Print PDF Report">📄 Report</a>
                        <button class="btn btn-danger btn-sm" onclick="deleteHistoryRecord(${item.id})">🗑️</button>
                    </td>
                </tr>
            `;
            tbody.insertAdjacentHTML('beforeend', row);
        });
    } catch (err) {
        console.error("Failed to load history:", err);
    }
}

async function deleteHistoryRecord(id) {
    if (!confirm('Are you sure you want to delete this diagnosis record?')) return;
    try {
        await fetch(`/api/history/${id}`, { method: 'DELETE' });
        loadHistoryData();
        loadAnalyticsData();
    } catch (err) {
        alert('Failed to delete record.');
    }
}

// ================= ANALYTICS =================
async function loadAnalyticsData() {
    try {
        const res = await fetch('/api/stats');
        const data = await res.json();

        document.getElementById('stat-total-scans').innerText = data.total_scans;
        document.getElementById('stat-tumour-scans').innerText = data.tumour_scans;
        document.getElementById('stat-normal-scans').innerText = data.normal_scans;

        if (data.model_metrics && data.model_metrics.accuracy) {
            document.getElementById('stat-model-acc').innerText = `${(data.model_metrics.accuracy * 100).toFixed(1)}%`;
        }

        // Render Chart.js Distribution Doughnut
        renderCategoryChart(data.class_counts);
    } catch (err) {
        console.error("Failed to load stats:", err);
    }
}

function renderCategoryChart(counts) {
    const ctx = document.getElementById('chart-class-distribution');
    if (!ctx) return;

    if (categoryChart) categoryChart.destroy();

    categoryChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Glioma', 'Meningioma', 'Pituitary', 'No Tumour'],
            datasets: [{
                data: [
                    counts['glioma'] || 0,
                    counts['meningioma'] || 0,
                    counts['pituitary'] || 0,
                    counts['notumor'] || 0
                ],
                backgroundColor: ['#ef4444', '#f59e0b', '#8b5cf6', '#10b981'],
                borderWidth: 2,
                borderColor: '#131c2e'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: { color: '#94a3b8', font: { family: 'Inter', size: 12 } }
                }
            }
        }
    });
}

// ================= ADMIN PORTAL =================
async function loadAdminData() {
    try {
        const usersRes = await fetch('/api/admin/users');
        if (usersRes.ok) {
            const usersData = await usersRes.json();
            const tbody = document.getElementById('admin-users-table-body');
            tbody.innerHTML = '';
            usersData.users.forEach(u => {
                tbody.insertAdjacentHTML('beforeend', `
                    <tr>
                        <td><strong>${u.username}</strong></td>
                        <td>${u.full_name}</td>
                        <td><span class="badge ${u.role === 'admin' ? 'badge-danger' : 'badge-info'}">${u.role}</span></td>
                    </tr>
                `);
            });
        }

        const logsRes = await fetch('/api/admin/logs');
        if (logsRes.ok) {
            const logsData = await logsRes.json();
            const tbody = document.getElementById('admin-logs-table-body');
            tbody.innerHTML = '';
            logsData.logs.forEach(l => {
                tbody.insertAdjacentHTML('beforeend', `
                    <tr>
                        <td style="font-size: 12px; color: var(--text-muted);">${l.timestamp}</td>
                        <td><strong>${l.username}</strong></td>
                        <td>${l.action}: <span style="color: var(--text-muted);">${l.details}</span></td>
                    </tr>
                `);
            });
        }
    } catch (err) {
        console.error("Admin data load error:", err);
    }
}
