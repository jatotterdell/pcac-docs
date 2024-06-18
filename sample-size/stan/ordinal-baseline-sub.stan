functions {
  // calculate the multinomial coefficient
  // required if want to include constants in log likelihood evaluation
  // - y: observed counts
  real multinomial_coef(vector y) {
    return lgamma(sum(y) + 1) - sum(lgamma(y + 1));
  }

  // make_cutpoints
  // - p: outcome level probabilities
  vector make_cutpoints(vector p, real scale) {
    int C = rows(p) - 1;
    vector[C] cutpoints;
    real running_sum = 0;
    for(c in 1:C) {
      running_sum += p[c];
      cutpoints[c] = logit(running_sum);
    }
    return scale * cutpoints;
  }

  // Pr(y == k) for k=1,...,K
  // - c: cut-points for outcome levels
  // - eta: linear predictor for each pattern
  matrix Pr(vector c, vector eta) {
    int N = num_elements(eta);
    int K = num_elements(c) + 1;
    matrix[N, K] out;
    // for stability, work on log-scale
    for (n in 1:N) {
      out[n, 1] = log1m_exp(-log1p_exp(-(eta[n] - c[1]))); // ln(1 - inv_logit(eta[n] - c[1]))
      out[n, K] = -log1p_exp(-(eta[n] - c[K-1]));          // ln(inv_logit(eta[n] - c[K-1]))
      for (k in 2:(K - 1)) {
        // ln(inv_logit(eta[n] - c[k-1]) - inv_logit(eta[n] - c[k]))
        out[n, k] = log_diff_exp(-log1p_exp(-(eta[n] - c[k-1])), -log1p_exp(-(eta[n] - c[k])));
      }
    }
    return exp(out);
  }

  row_vector Pr(vector c, real eta) {
    int K = num_elements(c) + 1;
    row_vector[K] out;
    out[1] = log1m_exp(-log1p_exp(-(eta - c[1]))); // ln(1 - inv_logit(eta[n] - c[1]))
    out[K] = -log1p_exp(-(eta - c[K-1]));          // ln(inv_logit(eta[n] - c[K-1]))
    for (k in 2:(K - 1)) {
        // ln(inv_logit(eta[n] - c[k-1]) - inv_logit(eta[n] - c[k]))
      out[k] = log_diff_exp(-log1p_exp(-(eta - c[k-1])), -log1p_exp(-(eta - c[k])));
    }

    return exp(out);
  }

  // log-likelihood (multinomial)
  // - p: level probabilities for each pattern
  // - y: observed count for each level for each pattern
  vector log_lik(matrix p, array[,] int y) {
    int N = dims(y)[1];
    int K = dims(y)[2];
    vector[N] out;
    for(n in 1:N) {
      out[n] = 0.0;
      for(k in 1:K) {
        out[n] += y[n, k] * log(p[n, k]);
      }
    }
    return out;
  }

  real log_lik_n(row_vector p, array[] int y) {
    int K = dims(y)[1];
    real out = 0.0;
    for(k in 1:K) {
      out += y[k] * log(p[k]);
    }
    return out;
  }

}

data {
  int N; // number of covariate patterns
  int K; // number of response levels
  array[N, K] int y; // response record x level
  vector[N] x; // treatment group
  array[N] int z; // baseline score
  vector[K] prior_counts; // prior for Dirichlet on cuts
  int prior_only;
}

transformed data {
  vector[N] multinom_coef;
  for(i in 1:N)
    multinom_coef[i] = multinomial_coef(to_vector(y[i]));
}

parameters {
  simplex[K] p0_1;
  simplex[K-1] p0_2;
  simplex[K-2] p0_3;
  simplex[K-3] p0_4;
  simplex[K-4] p0_5;
  real b_x;
}

transformed parameters {
  vector[K-1] alpha_1;
  vector[K-2] alpha_2;
  vector[K-3] alpha_3;
  vector[K-4] alpha_4;
  vector[K-5] alpha_5;
  matrix[N, K] p;
  vector[N] loglik; // store covariate pattern loglik contribution
  vector[N] eta = x * b_x;
  alpha_1 = make_cutpoints(p0_1, 1);
  alpha_2 = make_cutpoints(p0_2, 1);
  alpha_3 = make_cutpoints(p0_3, 1);
  alpha_4 = make_cutpoints(p0_4, 1);
  alpha_5 = make_cutpoints(p0_5, 1);
  for(n in 1:N) {
    if(z[n] == 1) {
      p[n] = Pr(alpha_1, eta[n]);
      loglik[n] = multinom_coef[n] + log_lik_n(p[n], y[n]);
    } else if (z[n] == 2) {
      p[n, 1] = 0.0;
      p[n, 2:K] = Pr(alpha_2, eta[n]);
      loglik[n] = multinom_coef[n] + log_lik_n(p[n, 2:K], y[n, 2:K]);
    } else if (z[n] == 3) {
      p[n, 1] = 0.0;
      p[n, 2] = 0.0;
      p[n, 3:K] = Pr(alpha_3, eta[n]);  
      loglik[n] = multinom_coef[n] + log_lik_n(p[n, 3:K], y[n, 3:K]);
    } else if (z[n] == 4) {
      p[n, 1] = 0.0;
      p[n, 2] = 0.0;
      p[n, 3] = 0.0;
      p[n, 4:K] = Pr(alpha_4, eta[n]);  
      loglik[n] = multinom_coef[n] + log_lik_n(p[n, 4:K], y[n, 4:K]);
    } else if (z[n] == 5) {
      p[n, 1] = 0.0;
      p[n, 2] = 0.0;
      p[n, 3] = 0.0;
      p[n, 4] = 0.0;
      p[n, 5:K] = Pr(alpha_5, eta[n]);  
      loglik[n] = multinom_coef[n] + log_lik_n(p[n, 5:K], y[n, 5:K]);
    }
  }
}

model {
  // Prior model
  target += normal_lpdf(b_x | 0, 5)
          + dirichlet_lpdf(p0_1 | prior_counts)
          + dirichlet_lpdf(p0_2 | prior_counts[2:K])
          + dirichlet_lpdf(p0_3 | prior_counts[3:K])
          + dirichlet_lpdf(p0_4 | prior_counts[4:K])
          + dirichlet_lpdf(p0_5 | prior_counts[5:K]);

  // Observational model
  if (!prior_only)
    target += loglik;
}

generated quantities {
  array[N, K] int y_rep;
  for (i in 1:N) {
    y_rep[i] = multinomial_rng(to_vector(p[i]), sum(y[i]));
  }
}
