// Function to switch between tabs
function openTab(evt, tabName) {
    const tabcontent = document.getElementsByClassName("tabcontent");
    for (let i = 0; i < tabcontent.length; i++) {
        tabcontent[i].style.display = "none";
    }

    const tablinks = document.getElementsByClassName("tablinks");
    for (let i = 0; i < tablinks.length; i++) {
        tablinks[i].className = tablinks[i].className.replace(" active", "");
    }

    document.getElementById(tabName).style.display = "block";
    evt.currentTarget.className += " active";
}

// Function to load all experiment data
async function loadAllExperiments() {
    try {
        // Add console log to check if function is called
        console.log('Loading experiments...');
        
        // First, fetch the list of experiment folders
        const response = await fetch('/list-experiments');
        const experiments = await response.json();
        
        console.log('Found experiments:', experiments);
        
        // Initialize arrays to store all metrics
        let allRougeMetrics = [];
        let allSquadMetrics = [];
        let allBertScoreMetrics = [];
        let allBleuMetrics = [];
        let allRetrievalMetrics = [];

        // Loop through each experiment folder
        for (const experiment of experiments) {
            try {
                console.log(`Loading data for experiment: ${experiment}`);
                
                // Load Rouge metrics
                const rougeResponse = await fetch(`/mlartifacts/0/${experiment}/artifacts/rouge.json`);
                if (!rougeResponse.ok) {
                    throw new Error(`HTTP error! status: ${rougeResponse.status}`);
                }
                const rougeData = await rougeResponse.json();
                console.log(`Rouge data for ${experiment}:`, rougeData);
                
                // Use run_name from rouge.json if available, otherwise use experiment folder name
                const experimentName = rougeData.run_name || experiment;
                
                allRougeMetrics.push({
                    experiment: experimentName,
                    ...rougeData
                });

                // Load Squad metrics
                try {
                    const squadResponse = await fetch(`/mlartifacts/0/${experiment}/artifacts/squad.json`);
                    if (squadResponse.ok) {
                        const squadData = await squadResponse.json();
                        console.log(`Squad data for ${experiment}:`, squadData);
                        
                        allSquadMetrics.push({
                            experiment: experimentName,
                            ...squadData
                        });
                    }
                } catch (error) {
                    console.warn(`Error loading Squad metrics for ${experiment}:`, error);
                }

                // Load BertScore metrics
                try {
                    const bertScoreResponse = await fetch(`/mlartifacts/0/${experiment}/artifacts/bert_score.json`);
                    if (bertScoreResponse.ok) {
                        const bertScoreData = await bertScoreResponse.json();
                        console.log(`BertScore data for ${experiment}:`, bertScoreData);

                        allBertScoreMetrics.push({
                            experiment: experimentName,
                            ...bertScoreData
                        });
                    }
                } catch (error) {
                    console.warn(`Error loading BertScore metrics for ${experiment}:`, error);
                }

                // Load Bleu metrics
                try {
                    const bleuResponse = await fetch(`/mlartifacts/0/${experiment}/artifacts/bleu.json`);
                    if (bleuResponse.ok) {
                        const bleuData = await bleuResponse.json();
                        console.log(`Bleu data for ${experiment}:`, bleuData);

                        allBleuMetrics.push({
                            experiment: experimentName,
                            ...bleuData
                        });
                    }
                } catch (error) {
                    console.warn(`Error loading Bleu metrics for ${experiment}:`, error);
                }

                // Load Retrieval metrics
                try {
                    const retrievalResponse = await fetch(`/mlartifacts/0/${experiment}/artifacts/retrieval.json`);
                    if (retrievalResponse.ok) {
                        const retrievalData = await retrievalResponse.json();
                        console.log(`Retrieval data for ${experiment}:`, retrievalData);

                        allRetrievalMetrics.push({
                            experiment: experimentName,
                            ...retrievalData
                        });
                    }
                } catch (error) {
                    console.warn(`Error loading Retrieval metrics for ${experiment}:`, error);
                }

            } catch (error) {
                console.warn(`Error loading data for experiment ${experiment}:`, error);
            }
        }

        console.log('All Rouge metrics:', allRougeMetrics);
        console.log('All Squad metrics:', allSquadMetrics);
        console.log('All BertScore metrics:', allBertScoreMetrics);
        console.log('All Bleu metrics:', allBleuMetrics);
        console.log('All Retrieval metrics:', allRetrievalMetrics);

        // Update all tables
        updateRougeTable(allRougeMetrics);
        updateSquadTable(allSquadMetrics);
        updateBertScoreTable(allBertScoreMetrics);
        updateBleuTable(allBleuMetrics);
        updateRetrievalTable(allRetrievalMetrics);

    } catch (error) {
        console.error('Error loading experiments:', error);
    }
}

// Function to update Rouge table
function updateRougeTable(data) {
    console.log('Updating Rouge table with data:', data);
    const tbody = document.querySelector('#rougeLeaderboard tbody');
    if (!tbody) {
        console.error('Rouge table tbody not found!');
        return;
    }
    
    tbody.innerHTML = '';
    
    // Sort data based on selected metric
    const sortMetric = document.getElementById('rougeSortDropdown').value;
    data.sort((a, b) => b[sortMetric] - a[sortMetric]);

    data.forEach((item, index) => {
        const row = tbody.insertRow();
        row.innerHTML = `
            <td>${index + 1}</td>
            <td>${item.experiment}</td>
            <td>${(item.rouge1 * 100).toFixed(2)}%</td>
            <td>${(item.rouge2 * 100).toFixed(2)}%</td>
            <td>${(item.rougeL * 100).toFixed(2)}%</td>
            <td>${(item.rougeLsum * 100).toFixed(2)}%</td>
        `;
    });
}

// Function to update SQuAD table
function updateSquadTable(data) {
    console.log('Updating Squad table with data:', data);
    const tbody = document.querySelector('#squadLeaderboard tbody');
    if (!tbody) {
        console.error('Squad table tbody not found!');
        return;
    }
    
    tbody.innerHTML = '';

    if (data.length === 0) return;
    
    // Sort data based on selected metric
    const sortMetric = document.getElementById('squadSortDropdown').value;
    data.sort((a, b) => b[sortMetric] - a[sortMetric]);

    data.forEach((item, index) => {
        const row = tbody.insertRow();
        row.innerHTML = `
            <td>${index + 1}</td>
            <td>${item.experiment}</td>
            <td>${(item.exact * 100).toFixed(2)}%</td>
            <td>${(item.f1 * 100).toFixed(2)}%</td>
            <td>${item.total}</td>
            <td>${(item.HasAns_exact * 100).toFixed(2)}%</td>
            <td>${(item.HasAns_f1 * 100).toFixed(2)}%</td>
            <td>${item.HasAns_total}</td>
            <td>${item.best_exact}</td>
            <td>${item.best_exact_thresh}</td>
            <td>${item.best_f1}</td>
            <td>${item.best_f1_thresh}</td>
        `;
    });
}

// Function to update BertScore table
function updateBertScoreTable(data) {
    console.log('Updating BertScore table with data:', data);
    const tbody = document.querySelector('#bertScoreLeaderboard tbody');
    if (!tbody) {
        console.error('BertScore table tbody not found!');
        return;
    }
    
    tbody.innerHTML = '';

    if (data.length === 0) return;
    
    // Sort data based on selected metric
    const sortMetric = document.getElementById('bertScoreSortDropdown')?.value || 'bert_score_f1';
    data.sort((a, b) => b[sortMetric] - a[sortMetric]);

    data.forEach((item, index) => {
        const row = tbody.insertRow();
        row.innerHTML = `
            <td>${index + 1}</td>
            <td>${item.experiment}</td>
            <td>${(item.bert_score_precision).toFixed(4)}</td>
            <td>${(item.bert_score_recall).toFixed(4)}</td>
            <td>${(item.bert_score_f1).toFixed(4)}</td>
        `;
    });
}

// Function to update Bleu table
function updateBleuTable(data) {
    console.log('Updating Bleu table with data:', data);
    const tbody = document.querySelector('#bleuLeaderboard tbody');
    if (!tbody) {
        console.error('Bleu table tbody not found!');
        return;
    }
    
    tbody.innerHTML = '';

    if (data.length === 0) return;
    
    // Sort data based on bleu
    data.sort((a, b) => b.bleu - a.bleu);

    data.forEach((item, index) => {
        const row = tbody.insertRow();
        row.innerHTML = `
            <td>${index + 1}</td>
            <td>${item.experiment}</td>
            <td>${(item.bleu).toFixed(4)}</td>
        `;
    });
}

// Function to update Retrieval table
function updateRetrievalTable(data) {
    console.log('Updating Retrieval table with data:', data);
    const tbody = document.querySelector('#retrievalLeaderboard tbody');
    if (!tbody) {
        console.error('Retrieval table tbody not found!');
        return;
    }
    
    tbody.innerHTML = '';

    if (data.length === 0) return;
    
    // Sort data based on selected metric (default to recall)
    const sortMetric = document.getElementById('retrievalSortDropdown')?.value || 'recall';
    data.sort((a, b) => b[sortMetric] - a[sortMetric]);

    data.forEach((item, index) => {
        // Calculate F1 if it doesn't exist
        const f1 = item.f1 || (
            item.precision && item.recall ? 
            (2 * item.precision * item.recall) / (item.precision + item.recall) : 
            0
        );
        
        const row = tbody.insertRow();
        row.innerHTML = `
            <td>${index + 1}</td>
            <td>${item.experiment}</td>
            <td>${(item.recall).toFixed(4)}</td>
            <td>${(item.precision).toFixed(4)}</td>
            <td>${(f1).toFixed(4)}</td>
        `;
    });
}

// Add event listeners
document.addEventListener('DOMContentLoaded', () => {
    // Set up event listeners for dropdowns
    const rougeSortDropdown = document.getElementById('rougeSortDropdown');
    if (rougeSortDropdown) {
        rougeSortDropdown.addEventListener('change', () => loadAllExperiments());
    }
    
    const squadSortDropdown = document.getElementById('squadSortDropdown');
    if (squadSortDropdown) {
        squadSortDropdown.addEventListener('change', () => loadAllExperiments());
    }
    
    const bertScoreSortDropdown = document.getElementById('bertScoreSortDropdown');
    if (bertScoreSortDropdown) {
        bertScoreSortDropdown.addEventListener('change', () => loadAllExperiments());
    }
    
    const bleuSortDropdown = document.getElementById('bleuSortDropdown');
    if (bleuSortDropdown) {
        bleuSortDropdown.addEventListener('change', () => loadAllExperiments());
    }
    
    const retrievalSortDropdown = document.getElementById('retrievalSortDropdown');
    if (retrievalSortDropdown) {
        retrievalSortDropdown.addEventListener('change', () => loadAllExperiments());
    }
    
    console.log('Page loaded, starting initial data load...');
    loadAllExperiments();
});