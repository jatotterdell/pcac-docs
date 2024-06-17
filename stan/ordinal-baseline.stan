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
  array[K-1] simplex[K] p0;
  real b_x;
}

transformed parameters {
  array[K-1] vector[K-1] alpha;
  matrix[N, K] p;
  vector[N] loglik; // store covariate pattern loglik contribution
  vector[N] eta = x * b_x;
  for(k in 1:K-1) {
    alpha[k] = make_cutpoints(p0[k], 1);
  }
  for(n in 1:N) {
    p[n] = Pr(alpha[z[n]], eta[n]);
  }
  loglik = multinom_coef + log_lik(p, y);
}

model {
  // Prior model
  target += normal_lpdf(b_x | 0, 1);
  for(k in 1:K-1) {
    target += dirichlet_lpdf(p0[k] | prior_counts);
  }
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
