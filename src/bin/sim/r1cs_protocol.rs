use zo0k::r1cs::{self, R1cs, SparseEntry, SparseMatrix};
use zo0k::{Blake3, Field, Gf2_256, Parameters, Protocol, Rng, StageParameters};

pub fn multi_stage_sparse_r1cs() -> Result<(), String> {
    let run = || -> zo0k::Result<()> {
        let one = Gf2_256::ONE;
        let entry = |row, column| SparseEntry { row, column, value: one };
        let a = SparseMatrix::new(3, 3, vec![entry(0, 1), entry(1, 2), entry(2, 1), entry(2, 2)])?;
        let b = SparseMatrix::new(3, 3, vec![entry(0, 2), entry(1, 0), entry(2, 0)])?;
        let c = SparseMatrix::new(3, 3, vec![entry(0, 0), entry(1, 1)])?;
        let instance = R1cs::new(vec![one], 2, a, b, c)?;
        let n = instance.num_variables();
        assert!(n >= 3);
        let params = Parameters {
            num_variables: n,
            stages: vec![StageParameters::new(2, 1024, 100), StageParameters::new(1, 1024, 100)],
            security_bits: 24,
            pow_bits: 0,
            base_case_pow_bits: 0,
            johnson_slack: 0.0002,
        };
        let protocol = Protocol::<Gf2_256, Blake3>::new(params)?;
        let mut rng = Rng::from_seed([87; 32]);
        let proof = r1cs::prove(&instance, &protocol, &[one, one], &mut rng)?;
        let pending = r1cs::start_verify(&instance, &protocol, &proof)?;
        assert!(pending.alpha().len() >= 2);
        let mut wrong_point = pending.alpha().to_vec();
        wrong_point[0] += one;
        let wrong = instance.evaluate_public_inputs(&wrong_point)?;
        if r1cs::prepare_opening(pending, wrong).is_ok() {
            return Err(zo0k::Error::InvalidInput("accepted matrix evaluations for a different point"));
        }
        let pending = r1cs::start_verify(&instance, &protocol, &proof)?;
        let right = instance.evaluate_public_inputs(pending.alpha())?;
        let check = r1cs::prepare_opening(pending, right)?;
        assert_eq!(check.folding_challenges().len(), 3);
        let evaluated = instance.evaluate_witness_matrices(&check)?;
        let duplicate = r1cs::start_verify(&instance, &protocol, &proof)?;
        let right = instance.evaluate_public_inputs(duplicate.alpha())?;
        let duplicate = r1cs::prepare_opening(duplicate, right)?;
        if r1cs::finish_verify(duplicate, evaluated).is_ok() {
            return Err(zo0k::Error::InvalidInput("accepted a scalar attached to another matrix request"));
        }
        let evaluated = instance.evaluate_witness_matrices(&check)?;
        r1cs::finish_verify(check, evaluated)
    };
    run().map_err(|error| error.to_string())
}

fn sparse_instance<F: zo0k::RsField>(alternate: bool) -> zo0k::Result<R1cs<F>> {
    let entry = |row, column| SparseEntry { row, column, value: F::ONE };
    let mut a = vec![entry(0, 1), entry(1, 2), entry(2, 1), entry(2, 2)];
    if alternate {
        a.reverse();
        a.extend([entry(0, 0), entry(0, 0)]);
    }
    R1cs::new(
        vec![F::ONE],
        2,
        SparseMatrix::new(3, 3, a)?,
        SparseMatrix::new(3, 3, vec![entry(0, 2), entry(1, 0), entry(2, 0)])?,
        SparseMatrix::new(3, 3, vec![entry(0, 0), entry(1, 1)])?,
    )
}

pub fn canonical_sparse_r1cs() -> Result<(), String> {
    let run = || -> zo0k::Result<()> {
        let system = sparse_instance::<zo0k::Gf2_128>(false)?;
        let equivalent = sparse_instance::<zo0k::Gf2_128>(true)?;
        let params = Parameters {
            num_variables: system.num_variables(),
            stages: vec![StageParameters::new(2, 1024, 100)],
            security_bits: 24,
            pow_bits: 0,
            base_case_pow_bits: 0,
            johnson_slack: 0.0002,
        };
        let protocol = Protocol::<zo0k::Gf2_128, zo0k::Keccak256>::new(params)?;
        let one = zo0k::Gf2_128::ONE;
        let proof = r1cs::prove(&system, &protocol, &[one, one], &mut Rng::from_seed([12; 32]))?;
        let proof_equivalent =
            r1cs::prove(&equivalent, &protocol, &[one, one], &mut Rng::from_seed([12; 32]))?;
        if proof != proof_equivalent {
            return Err(zo0k::Error::InvalidInput("equivalent sparse matrices give different proofs"));
        }
        let check = |proof: &zo0k::Proof| {
            let pending = r1cs::start_verify(&equivalent, &protocol, proof)?;
            let public = equivalent.evaluate_public_inputs(pending.alpha())?;
            let query = r1cs::prepare_opening(pending, public)?;
            let folded = equivalent.evaluate_witness_matrices(&query)?;
            r1cs::finish_verify(query, folded)
        };
        check(&proof)?;
        r1cs::verify(&equivalent, &protocol, &proof)?;
        let bounds = r1cs::round_soundness(&equivalent, &protocol)?;
        if !(bounds.total_bits >= 24.0 && bounds.total_bits < bounds.opening_bits) {
            return Err(zo0k::Error::InvalidInput("the composed R1CS bound omits reduction error"));
        }
        let mut trailing = proof.clone();
        trailing.0.push(0);
        for bad in [zo0k::Proof(Vec::new()), zo0k::Proof(proof.0[..proof.0.len() - 1].to_vec()), trailing] {
            if check(&bad).is_ok() {
                return Err(zo0k::Error::InvalidInput("accepted a malformed R1CS proof"));
            }
        }
        Ok(())
    };
    run().map_err(|error| error.to_string())
}
