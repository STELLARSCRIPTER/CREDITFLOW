#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <map>
#include <array>
#include <cmath>
#include <random>
#include <iomanip>
#include <algorithm>
#include <numeric>
#include <cstdint>

using namespace std;

struct Loan {
    string vintage;
    string grade;
    int term_months;
    double funded_amnt;
    string actual_event;
    // Compact hazard storage: 3 floats per month
    vector<float> h_def;
    vector<float> h_pre;
    vector<float> h_early;
};

vector<string> split(const string& s, char delim) {
    vector<string> elems;
    stringstream ss(s);
    string item;
    while (getline(ss, item, delim)) elems.push_back(item);
    return elems;
}

int main() {
    cout << "CREDITFLOW - Monte Carlo Backtester (v3 compact)" << endl;
    cout << "=================================================" << endl;

    // Load hazards
    map<string, array<float, 3>> hazard_map;
    ifstream h_file("hazards_2015.csv");
    if (!h_file.is_open()) { cerr << "Cannot open hazards_2015.csv" << endl; return 1; }
    string line;
    getline(h_file, line);
    while (getline(h_file, line)) {
        auto c = split(line, ',');
        if (c.size() < 8) continue;
        try {
            string key = c[1] + "_" + c[2] + "_" + c[3];
            hazard_map[key] = { (float)stod(c[5]), (float)stod(c[6]), (float)stod(c[7]) };
        } catch (...) {}
    }
    cout << "Loaded " << hazard_map.size() << " hazard cohorts." << endl;

    // Load loans with compact per-loan hazard vectors
    vector<Loan> loans;
    ifstream l_file("actuals_2015.csv");
    if (!l_file.is_open()) { cerr << "Cannot open actuals_2015.csv" << endl; return 1; }
    getline(l_file, line);
    int skipped = 0;
    while (getline(l_file, line)) {
        auto c = split(line, ',');
        if (c.size() < 8) { skipped++; continue; }
        try {
            Loan L;
            L.vintage = c[1];
            L.grade = c[2];
            L.term_months = stoi(c[3]);
            L.funded_amnt = stod(c[4]);
            L.actual_event = c[6];

            L.h_def.assign(L.term_months + 1, 0.0f);
            L.h_pre.assign(L.term_months + 1, 0.0f);
            L.h_early.assign(L.term_months + 1, 0.0f);

            for (int m = 1; m <= L.term_months; ++m) {
                string key = L.grade + "_" + c[3] + "_" + to_string(m);
                auto it = hazard_map.find(key);
                if (it != hazard_map.end()) {
                    L.h_def[m] = it->second[0];
                    L.h_pre[m] = it->second[1];
                    L.h_early[m] = it->second[2];
                }
            }
            loans.push_back(move(L));
        } catch (...) {
            skipped++;
        }
    }
    cout << "Loaded " << loans.size() << " loans";
    if (skipped) cout << " (skipped " << skipped << " bad rows)";
    cout << "." << endl;

    if (loans.empty()) { cerr << "No loans loaded." << endl; return 1; }

    const double LGD = 0.9011;
    const int N_SIMS = 1000;

    cout << "\nRunning " << N_SIMS << " Monte Carlo simulations..." << endl;

    mt19937_64 rng(42);
    uniform_real_distribution<float> U(0.0f, 1.0f);

    vector<double> sim_default_rates(N_SIMS);
    vector<double> sim_prepay_rates(N_SIMS);
    vector<double> sim_losses(N_SIMS);

    long total_actual_defaults = 0, total_actual_prepays = 0;
    double total_actual_loss = 0.0;
    for (const auto& l : loans) {
        if (l.actual_event == "default") {
            total_actual_defaults++;
            total_actual_loss += l.funded_amnt * LGD;
        } else if (l.actual_event == "prepaid" || l.actual_event == "prepaid_early") {
            total_actual_prepays++;
        }
    }

    for (int sim = 0; sim < N_SIMS; ++sim) {
        long sim_defaults = 0, sim_prepays = 0;
        double sim_loss = 0.0;

        for (const auto& l : loans) {
            const float* hd = l.h_def.data();
            const float* hp = l.h_pre.data();
            const float* he = l.h_early.data();
            int n = l.term_months;
            for (int m = 1; m <= n; ++m) {
                float u = U(rng);
                if (u < hd[m]) {
                    sim_defaults++;
                    sim_loss += l.funded_amnt * LGD;
                    break;
                } else if (u < hd[m] + hp[m] + he[m]) {
                    sim_prepays++;
                    break;
                }
            }
        }

        sim_default_rates[sim] = 100.0 * sim_defaults / loans.size();
        sim_prepay_rates[sim] = 100.0 * sim_prepays / loans.size();
        sim_losses[sim] = sim_loss;

        if ((sim + 1) % 100 == 0) {
            cout << "  Sim " << (sim + 1) << "/" << N_SIMS << " done" << endl;
        }
    }

    auto pct = [](vector<double> v, double p) {
        sort(v.begin(), v.end());
        int idx = min((int)v.size() - 1, (int)(p * v.size()));
        return v[idx];
    };
    auto mean_of = [](const vector<double>& v) {
        return accumulate(v.begin(), v.end(), 0.0) / v.size();
    };

    double actual_default_pct = 100.0 * total_actual_defaults / loans.size();
    double actual_prepay_pct = 100.0 * total_actual_prepays / loans.size();

    cout << "\n========== RESULTS ==========" << endl;
    cout << fixed << setprecision(2);

    cout << "\n--- Default Rate (%) ---" << endl;
    cout << "Actual:   " << actual_default_pct << "%" << endl;
    cout << "MC Mean:  " << mean_of(sim_default_rates) << "%" << endl;
    cout << "MC P5:    " << pct(sim_default_rates, 0.05) << "%" << endl;
    cout << "MC P50:   " << pct(sim_default_rates, 0.50) << "%" << endl;
    cout << "MC P95:   " << pct(sim_default_rates, 0.95) << "%" << endl;

    cout << "\n--- Prepayment Rate (%) ---" << endl;
    cout << "Actual:   " << actual_prepay_pct << "%" << endl;
    cout << "MC Mean:  " << mean_of(sim_prepay_rates) << "%" << endl;
    cout << "MC P50:   " << pct(sim_prepay_rates, 0.50) << "%" << endl;

    cout << "\n--- Portfolio Loss ($) ---" << endl;
    cout << "Actual:   $" << total_actual_loss << endl;
    cout << "MC Mean:  $" << mean_of(sim_losses) << endl;
    cout << "MC P5:    $" << pct(sim_losses, 0.05) << endl;
    cout << "MC P50:   $" << pct(sim_losses, 0.50) << endl;
    cout << "MC P95:   $" << pct(sim_losses, 0.95) << endl;

    ofstream out("mc_distribution.csv");
    out << "sim,default_rate,prepay_rate,loss\n";
    for (int i = 0; i < N_SIMS; ++i) {
        out << i << "," << sim_default_rates[i] << ","
            << sim_prepay_rates[i] << "," << sim_losses[i] << "\n";
    }
    out.close();
    cout << "\nSaved mc_distribution.csv" << endl;

    return 0;
}