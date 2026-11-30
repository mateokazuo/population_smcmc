import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

def auroc(avg_cpdag, true_cpdag):
    return roc_auc_score(true_cpdag.flatten(), avg_cpdag.flatten())

def aucpr(avg_cpdag, true_cpdag):
    return average_precision_score(true_cpdag.flatten(), avg_cpdag.flatten())

class mcmc_output:
    def __init__(self, outs, args):
        self.args = args
        self.is_pop = args['Type'] == 'Population'
        self.is_sgt = args['Type'] == 'Ensemble'
        if self.is_pop:
            self.cpdag_array = None
            self.avg_cpdag = outs[0]
            self.scores = outs[1]
            self.swap_probs = outs[2]
            self.proposed_t = outs[3]
            self.accepted_t = outs[4]
            self.temp_rates = self.accepted_t/self.proposed_t
        elif self.is_sgt:
            self.cpdag_array = outs[0]
            self.avg_cpdag = np.mean(self.cpdag_array, axis=0)
            self.scores = outs[1]
            self.swap_probs = None
            self.proposed_t = None
            self.accepted_t = None
            self.temp_rates = None
        else:
            self.cpdag_array = None
            self.avg_cpdag = outs[0]
            self.scores = outs[1]
            self.swap_probs = None
            self.proposed_t = None
            self.accepted_t = None
            self.temp_rates = None
    def scatter(self, true_cpdag):
        #scatter_true = np.where(true_cpdag, self.avg_cpdag)
        #scatter_false = np.where(~true_cpdag, self.avg_cpdag)
        scatter_true = self.avg_cpdag.flatten()[true_cpdag.flatten()]
        scatter_false = self.avg_cpdag.flatten()[~true_cpdag.flatten()]
        return [scatter_true, scatter_false]
    def get_auroc(self, true_cpdag):
        return auroc(self.avg_cpdag, true_cpdag)
    def get_aucpr(self, true_cpdag):
            return aucpr(self.avg_cpdag, true_cpdag)
    def split_arrays(self, true_cpdag):
        if not self.is_sgt:
            return None
        scatters_true = np.array([np.where(true_cpdag, cpdag, 0.0) for cpdag in self.cpdag_array])
        scatters_false  = np.array([np.where(~true_cpdag, cpdag, 0.0) for cpdag in self.cpdag_array])
        aurocs = np.array([auroc(cpdag, true_cpdag) for cpdag in self.cpdag_array])
        aucprs = np.array([aucpr(cpdag, true_cpdag) for cpdag in self.cpdag_array])
        return aurocs, aucprs, np.array([scatters_true, scatters_false])
    def __len__(self):
        return len(self.args['t_ladder'])
    def export(self, filename):
        np.savez_compressed(filename, args=self.args, cpdag_array=self.cpdag_array, avg_cpdag=self.avg_cpdag, scores=self.scores, swap_probs=self.swap_probs, proposed_t=self.proposed_t, accepted_t=self.accepted_t)

def import_save(filename):
    f = np.load(filename, allow_pickle=True)
    return mcmc_output([f['cpdag_array'], f['avg_cpdag'], f['scores'], f['swap_probs'], f['proposed_t'], f['accepted_t']], f['args'])
