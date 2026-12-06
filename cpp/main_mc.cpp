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

using namespace std;

struct Loan {
    string vintage;
    string grade;
    int term_months;
    double funded_amnt;
    double int_rate;
    string actual_event;
    int months_observed;
    int default_age;
    double exposure_at_default;
    vector<float> h_def, h_pre, h_early;
    vector<double> balance_sched;
};

vector<string> split(const string& s, char delim) {
    vector<string> elems;
    stringstream ss(s);
    string item;
    while (getline(ss, item, delim)) elems.push_back(item);
    return elems;
}

void build_schedule(Loan& L) {
    L.balance_sched.assign(L.term_months + 1, 0.0);
    L.balance_sched[0] = L.funded_amnt;
    double r = L.int_rate / 100.0 / 12.0;
    if (L.term_months <= 0) return;
    double pmt = (r == 0.0)
        ? L.funded_amnt / L.term_months
        : L.funded_amnt * r / (1.0 - pow(1.0 + r, -L.term_months));
    double bal = L.funded_amnt;
    for (int m = 1; m <= L.term_months; ++m) {
        double interest = bal * r;
        double principal = pmt - interest;
        if (m == L.term_months) principal = bal;
        bal -= principal;
        if (bal < 0) bal = 0;
        L.balance_sched[m] = bal;
    }
}

bool in_cohort(const Loan& l, int H) {
    bool observed_beyond_H = (l.months_observed >= H);
    bool defaulted_within_H = (l.actual_event == "default" && l.default_age > 0 && l.default_age <= H);
    bool prepaid_within_H = ((l.actual_event == "prepaid" || l.actual_event == "prepaid_early")
                             && l.months_observed <= H);
    bool paid_off_within_H = (l.actual_event == "paid_scheduled" && l.months_observed <= H);
    return observed_beyond_H || defaulted_within_H || prepaid_within_H || paid_off_within_H;
}

int main() {
    cout << "CREDITFLOW - Monte Carlo Backtester (fixed-horizon, corrected)" << endl;
    cout << "==============================================================" << endl;

    const int HORIZON = 24;
    const double LGD = 0.9011;
    const int N_SIMS = 1000;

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

    vector<Loan> loans;
    ifstream l_file("actuals_2015.csv");
    if (!l_file.is_open()) { cerr << "Cannot open actuals_2015.csv" << endl; return 1; }
    getline(l_file, line);
    int skipped = 0, cohort_size = 0;
    while (getline(l_file, line)) {
        auto c = split(line, ',');
        if (c.size() < 11) { skipped++; continue; }
        try {
            Loan L;
            L.vintage = c[1];
            L.grade = c[2];
            L.term_months = stoi(c[3]);
            L.funded_amnt = stod(c[4]);
            L.int_rate = stod(c[5]);
            L.actual_event = c[6];
            L.months_observed = stoi(c[7]);
            L.default_age = stoi(c[8]);
            L.exposure_at_default = stod(c[9]);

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
            build_schedule(L);

            if (in_cohort(L, HORIZON)) {
                loans.push_back(move(L));
                cohort_size++;
            }
        } catch (...) { skipped++; }
    }
    cout << "Loaded " << cohort_size << " loans in " << HORIZON << "-month cohort";
    if (skipped) cout << " (skipped " << skipped << " bad rows)";
    cout << "." << endl;

    // Actuals within horizon
    long actual_defaults = 0, actual_prepays = 0;
    double actual_loss = 0.0;
    for (const auto& l : loans) {
        if (l.actual_event == "default" && l.default_age > 0 && l.default_age <= HORIZON) {
            actual_defaults++;
            actual_loss += l.exposure_at_default * LGD;
        }
        if ((l.actual_event == "prepaid" || l.actual_event == "prepaid_early") && l.months_observed <= HORIZON) {
            actual_prepays++;
        }
    }

    cout << "\nRunning " << N_SIMS << " Monte Carlo simulations at " << HORIZON << "-month horizon..." << endl;
    mt19937_64 rng(42);
    uniform_real_distribution<float> U(0.0f, 1.0f);

    vector<double> sim_default_rates(N_SIMS), sim_prepay_rates(N_SIMS), sim_losses(N_SIMS);

    for (int sim = 0; sim < N_SIMS; ++sim) {
        long sim_def = 0, sim_pre = 0;
        double sim_loss = 0.0;
        for (const auto& l : loans) {
            int max_m = min(HORIZON, l.term_months);
            for (int m = 1; m <= max_m; ++m) {
                float u = U(rng);
                if (u < l.h_def[m]) {
                    sim_def++;
                    sim_loss += l.balance_sched[m - 1] * LGD;
                    break;
                } else if (u < l.h_def[m] + l.h_pre[m] + l.h_early[m]) {
                    sim_pre++;
                    break;
                }
            }
        }
        sim_default_rates[sim] = 100.0 * sim_def / loans.size();
        sim_prepay_rates[sim] = 100.0 * sim_pre / loans.size();
        sim_losses[sim] = sim_loss;
        if ((sim + 1) % 200 == 0) cout << "  Sim " << (sim + 1) << "/" << N_SIMS << " done" << endl;
    }

    auto pct = [](vector<double> v, double p) {
        sort(v.begin(), v.end());
        int idx = min((int)v.size() - 1, (int)(p * v.size()));
        return v[idx];
    };
    auto mean_of = [](const vector<double>& v) {
        return accumulate(v.begin(), v.end(), 0.0) / v.size();
    };

    double act_def_pct = 100.0 * actual_defaults / loans.size();
    double act_pre_pct = 100.0 * actual_prepays / loans.size();

    cout << "\n========== RESULTS @ " << HORIZON << "-MONTH HORIZON ==========" << endl;
    cout << fixed << setprecision(2);

    cout << "\n--- Default Rate (%) ---" << endl;
    cout << "Actual:   " << act_def_pct << "%" << endl;
    cout << "MC Mean:  " << mean_of(sim_default_rates) << "%" << endl;
    cout << "MC P5:    " << pct(sim_default_rates, 0.05) << "%" << endl;
    cout << "MC P50:   " << pct(sim_default_rates, 0.50) << "%" << endl;
    cout << "MC P95:   " << pct(sim_default_rates, 0.95) << "%" << endl;

    cout << "\n--- Prepayment Rate (%) ---" << endl;
    cout << "Actual:   " << act_pre_pct << "%" << endl;
    cout << "MC Mean:  " << mean_of(sim_prepay_rates) << "%" << endl;
    cout << "MC P50:   " << pct(sim_prepay_rates, 0.50) << "%" << endl;

    cout << "\n--- Portfolio Loss ($) ---" << endl;
    cout << "Actual:   $" << actual_loss << endl;
    cout << "MC Mean:  $" << mean_of(sim_losses) << endl;
    cout << "MC P5:    $" << pct(sim_losses, 0.05) << endl;
    cout << "MC P50:   $" << pct(sim_losses, 0.50) << endl;
    cout << "MC P95:   $" << pct(sim_losses, 0.95) << endl;

    ofstream out("mc_distribution.csv");
    out << "sim,default_rate,prepay_rate,loss\n";
    for (int i = 0; i < N_SIMS; ++i)
        out << i << "," << sim_default_rates[i] << "," << sim_prepay_rates[i] << "," << sim_losses[i] << "\n";
    out.close();
    cout << "\nSaved mc_distribution.csv" << endl;
    return 0;
}