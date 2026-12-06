#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <map>
#include <cmath>
#include <iomanip>

using namespace std;

const double LGD = 0.9011;

struct Loan {
    int id;
    string vintage;
    string grade;
    int term_months;
    double funded_amnt;
    double int_rate;
    string actual_event;
    int months_observed;
    int default_age;          // -1 if not defaulted
    double exposure_at_default;
};

struct Hazard {
    double h_default;
    double h_prepaid;
    double h_prepaid_early;
};

vector<string> split(const string& s, char delim) {
    vector<string> elems;
    stringstream ss(s);
    string item;
    while (getline(ss, item, delim)) elems.push_back(item);
    return elems;
}

double scheduled_balance(double principal, double apr_pct, int term, int month) {
    double r = apr_pct / 100.0 / 12.0;
    if (r == 0.0) return principal * (1.0 - (double)month / term);
    double pmt = principal * r / (1.0 - pow(1.0 + r, -term));
    double balance = principal;
    for (int i = 0; i < month; ++i) {
        double interest = balance * r;
        double principal_paid = pmt - interest;
        balance -= principal_paid;
        if (balance < 0) balance = 0;
    }
    return balance;
}

void run_horizon(const vector<Loan>& loans,
                 const map<string, Hazard>& hazard_map,
                 int H) {
    cout << "\n========== BACKTEST @ " << H << "-MONTH HORIZON ==========" << endl;

    long n_loans = 0;
    double expected_defaults = 0.0;
    double expected_prepays = 0.0;
    long actual_defaults = 0;
    long actual_prepays = 0;
    double total_predicted_loss = 0.0;
    double total_actual_loss = 0.0;

    for (const auto& loan : loans) {
        // Cohort filter: was the loan's fate within H months fully observed?
        bool observed_beyond_H = (loan.months_observed >= H);
        bool defaulted_within_H = (loan.actual_event == "default" && loan.default_age > 0 && loan.default_age <= H);
        bool prepaid_within_H = ((loan.actual_event == "prepaid" || loan.actual_event == "prepaid_early")
                                 && loan.months_observed <= H);
        bool paid_off_within_H = (loan.actual_event == "paid_scheduled" && loan.months_observed <= H);

        if (!(observed_beyond_H || defaulted_within_H || prepaid_within_H || paid_off_within_H)) continue;
        n_loans++;

        // ---- Predictions: cumulative hazard up to H ----
        double survival_prob = 1.0;
        double prob_default = 0.0;
        double prob_prepay = 0.0;
        double expected_loss_loan = 0.0;

        int max_month = min(H, loan.term_months);
        for (int m = 1; m <= max_month; ++m) {
            string key = loan.grade + "_" + to_string(loan.term_months) + "_" + to_string(m);
            auto it = hazard_map.find(key);
            if (it == hazard_map.end()) continue;
            Hazard h = it->second;

            double p_def = survival_prob * h.h_default;
            double p_pre = survival_prob * (h.h_prepaid + h.h_prepaid_early);

            prob_default += p_def;
            prob_prepay += p_pre;

            double ead_m = scheduled_balance(loan.funded_amnt, loan.int_rate, loan.term_months, m);
            expected_loss_loan += p_def * ead_m * LGD;

            survival_prob *= (1.0 - h.h_default - h.h_prepaid - h.h_prepaid_early);
        }

        expected_defaults += prob_default;
        expected_prepays += prob_prepay;
        total_predicted_loss += expected_loss_loan;

        // ---- Actuals: events within H months ----
        if (loan.actual_event == "default" && loan.default_age > 0 && loan.default_age <= H) {
            actual_defaults++;
            total_actual_loss += loan.exposure_at_default * LGD;
        }
        if ((loan.actual_event == "prepaid" || loan.actual_event == "prepaid_early")
            && loan.months_observed <= H) {
            actual_prepays++;
        }
    }

    double actual_default_pct = 100.0 * actual_defaults / n_loans;
    double predicted_default_pct = 100.0 * expected_defaults / n_loans;
    double actual_prepay_pct = 100.0 * actual_prepays / n_loans;
    double predicted_prepay_pct = 100.0 * expected_prepays / n_loans;

    cout << fixed << setprecision(2);
    cout << "Cohort (fate within " << H << "mo observed): " << n_loans << endl;
    cout << "\n--- Default Rate ---" << endl;
    cout << "Actual:    " << actual_default_pct << "%" << endl;
    cout << "Predicted: " << predicted_default_pct << "%" << endl;
    cout << "Error:     " << (predicted_default_pct - actual_default_pct) << " pp" << endl;
    cout << "\n--- Prepayment Rate ---" << endl;
    cout << "Actual:    " << actual_prepay_pct << "%" << endl;
    cout << "Predicted: " << predicted_prepay_pct << "%" << endl;
    cout << "Error:     " << (predicted_prepay_pct - actual_prepay_pct) << " pp" << endl;
    cout << "\n--- Portfolio Loss (on cohort) ---" << endl;
    cout << "Actual:    $" << total_actual_loss << endl;
    cout << "Predicted: $" << total_predicted_loss << endl;
    if (total_actual_loss > 0) {
        double loss_err = (total_predicted_loss - total_actual_loss) / total_actual_loss * 100.0;
        cout << "Error:     " << loss_err << "%" << endl;
    }
}

int main() {
    cout << "Starting CREDITFLOW C++ Backtester (fixed-horizon)..." << endl;

    map<string, Hazard> hazard_map;
    ifstream h_file("hazards_2015.csv");
    string line;
    getline(h_file, line);
    while (getline(h_file, line)) {
        auto cols = split(line, ',');
        if (cols.size() < 8) continue;
        try {
            string key = cols[1] + "_" + cols[2] + "_" + cols[3];
            hazard_map[key] = {stod(cols[5]), stod(cols[6]), stod(cols[7])};
        } catch (...) {}
    }
    cout << "Loaded " << hazard_map.size() << " hazard cohorts." << endl;

    vector<Loan> loans;
    ifstream l_file("actuals_2015.csv");
    getline(l_file, line);
    int skipped = 0;
    while (getline(l_file, line)) {
        auto c = split(line, ',');
        if (c.size() < 11) { skipped++; continue; }
        try {
            loans.push_back({
                stoi(c[0]), c[1], c[2], stoi(c[3]),
                stod(c[4]), stod(c[5]), c[6],
                stoi(c[7]),       // months_observed
                stoi(c[8]),       // default_age
                stod(c[9])        // exposure_at_default
            });
        } catch (...) { skipped++; }
    }
    cout << "Loaded " << loans.size() << " loans";
    if (skipped) cout << " (skipped " << skipped << " bad rows)";
    cout << "." << endl;

    run_horizon(loans, hazard_map, 24);
    run_horizon(loans, hazard_map, 36);

    return 0;
}