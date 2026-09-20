1 
DACS bachelor thesis plan Spring 2026 S2 per 21-11-2025 
 
 
Bachelor thesis plan 
Spring 2026 - Plan submission deadline: 16/01/2026 
Department of Advanced Computing Sciences 
Board of Examiners 
Personal Details 
Name: (Student’s family name and first names)  
 
Andreas Binder 
Student number: (Student’s ID number as provided by university) 
 
i6346401 
Start date of thesis research: (Cannot be prior to receiving BoE permission, hence must be in the future) 
End of january? (not sure when BoE permission gets given) 
Expected graduation date: (Date of the regular bachelor conference where the thesis will be defended:  
• 
Regular defence: 5-17 June 2026 (TBA) / Resit defence: 24-28 August 2026 (TBA) 
17 June 2026 
 
Supervision details 
The thesis supervisors are DACS staff members that give process based and content-based supervision. At least one of 
the thesis supervisor acts as an examiner. External supervisors are listed in the next section. 
Name DACS thesis supervisor 1:  Joel Karel 
Name DACS thesis supervisor 2: optional 
Name DACS thesis supervisor 3: optional 
Frequency of contact between DACS thesis supervisor(s) and student:       
Bi-weekly to monthly, as needed 
External collaboration 
☐ 
This thesis involves an external collaboration (check if an external party if actively involved) 
In case this thesis is not part of an external collaboration proceed to the section “assessment”. 
Name external institute:  
(Name the institute of external collaboration. In the case of multiple institutes, name 
the most important one and add an appendix with an overview of external parties) 
      
This is:  
Location external institute: 
      
14/1/


2 
DACS bachelor thesis plan Spring 2026 S2 per 21-11-2025 
 
Name external supervisor: 
      
Frequency of contact between the external supervisor(s)/advisor(s) and student:        
Frequency of contact between the external supervisor(s)/advisor(s) and DACS thesis advisor(s):           
☐ 
The student will be hosted by/have a secondment at the external institute (Check this if the student will work 
as an internal at the external institute or be visiting the external institute for a period larger than two weeks) 
The student will be hosted by the external institute for: 
☐ 
The entire period 
☐ 
A period of       weeks 
During this period, the work times of the student are as follows:       
☐ 
There is a confidentiality agreement with the following clauses: (check when applicable) 
 
☐ 
The code developed will remain property of the external institute 
 
☐ 
Special permission has been obtained for limited confidentiality (See Rules and Regulations and 
attach documents) 
Note that all thesis must be sent to the DACS Student Affairs Office for storing, where they can be labelled 
“confidential”, but DACS committees and assessment committees (visitatie commissies) will always have 
(confidential) access for auditing purposes. 
UM emphasizes that it is in your best interest to have the standardised UM threefold internship agreement signed, so 
that your rights and duties for an internship are ensured in accordance with UM standards. You can find this 
agreement (and more important information) here: sign in to the Maastricht University intranet and navigate to 
Home > DACS students > My studies > Thesis bachelor and on the page, there is a section which includes the form. 
Please select the agreement corresponding to your internship location, whether it is within or outside the 
Netherlands.  
On behalf of the external institute,      , consents with this thesis plan 
Signature:        
Date of signing:       
Assessment 
The assessment will be based on: 
 
(Specify the terms of assessment that at least should contain the thesis, process and the presentation) 
☒ 
The contents and form of the thesis, which must at least be sufficient for passing the thesis 
☒ 
A (software) product that accompanies the thesis 
☒ 
The presentation 
☒ 
The process 
☐ 
(optional) 
14/1/11432026


3 
DACS bachelor thesis plan Spring 2026 S2 per 21-11-2025 
 
Thesis details 
Thesis title: 
High-Performance Singular Spectrum Decomposition: Algorithmic Optimization for Real-Time Non-Stationary Fault 
Diagnosis on Edge Devices 
Description of the assignment:  
The primary objective of this thesis is to engineer a high-performance, deterministic implementation of Singular 
Spectrum Decomposition (SSD), transforming it from a computationally expensive tool into an edge-deployable 
solution for industrial fault diagnosis. 
While SSD has theoretically proven superior to industry standards like Empirical Mode Decomposition (EMD) in 
handling non-stationary signals, its adoption is hindered by extreme computational costs. The standard 
implementation requires constructing a massive Trajectory Matrix (Memory complexity O(N ⋅ L)) and performing 
Singular Value Decomposition (Time complexity O(N^3)), making it infeasible for long signals or microcontroller 
deployment. 
Although prior research (e.g., Kotala & Bonizzi, 2014) has demonstrated the potential for algorithmic speedups via 
Randomized SSD, these approaches often suffer from stochastic inconsistency (run-to-run variance) and fail to 
address the fundamental memory bottleneck. This thesis aims to bridge that gap by combining Implicit Matrix 
Operators with a Fixed-Seed Randomized SVD, rendering the algorithm both lightweight (O(N) RAM) and 
mathematically reproducible. 
 
Research Goals & Methodology: 
Implementation and validation of "Fast SSD", an optimized version of the algorithm that reduces complexity 
significantly with minor sacrifices to mathematical accuracy. The research focuses on three core optimizations: 
1. Implicit Matrix-Vector Multiplication: Replacing the explicit construction of the Trajectory Matrix with FFT-
based circular convolution operators, reducing memory complexity from O(N ⋅ L) to O(N). 
2. Randomized SVD (rSVD): Implementing a custom fixed-seed probabilistic decomposition solver that utilizes 
the implicit operators to extract principal components in O(N log N) time, ensuring bit-exact reproducibility 
while  bypassing standard solver bottlenecks. 
3. Real-Time Implementation: Porting the optimized logic to C++ to eliminate interpreter overhead, 
benchmarking the system against 'Hard Real-Time' constraints (Processing Time < Recording Time) for 
vibration analysis. (extension in case I finish both of these early) 
Validation: 
The optimized algorithm will be rigorously benchmarked against standard EMD and the original SSD implementation 
using the CWRU Bearing Dataset and synthetic torture-test signals (Intermittent Sine, Chirps). Metrics will focus on 
Execution Time, Peak RAM Usage, and Orthogonality of extracted components. To address concerns regarding the 
stochastic nature of rSVD, a reproducibility analysis will be conducted, measuring the variance of extracted 
components across 1000 Monte Carlo runs to confirm that the fixed-seed implementation yields deterministic 
results. 
While validated on industrial bearing faults, the proposed algorithmic optimizations render SSD applicable to a 
broader class of real-time edge computing challenges, including wearable arrhythmia detection. 


4 
DACS bachelor thesis plan Spring 2026 S2 per 21-11-2025 
 
 
Planning:  
Thesis Planning 
Problem statement: 
While Singular Spectrum Decomposition (SSD) offers superior spectral resolution and artifact suppression for non-
stationary industrial signals compared to EMD and FFT, its high time complexity (O(N^3)) and memory footprint (O(N 
⋅ L)) render it unsuitable for real-time deployment on resource-constrained edge hardware. 
 
Research questions: 
1. Computational Efficiency: Can replacing explicit Trajectory Matrix construction with Implicit FFT-based 
Convolution reduce the memory complexity of SSD from O(N⋅ L) to O(N) while maintaining numerical 
precision? 
2. Algorithmic Speed: Can a Fixed-Seed Randomized SVD implementation achieve O(N \og N) computational 
complexity while maintaining diagnostic consistency (zero variance) comparable to deterministic solvers 
(ARPACK)? 
3. Comparative Accuracy: Does the optimized SSD implementation maintain superior component separation 
(orthogonality) compared to Empirical Mode Decomposition (EMD) when analyzing signals with intermittent 
transients and high noise? 
4. Autonomy: Can a spectral-heuristic initialization method effectively automate the selection of the 
embedding dimension (L), rendering the algorithm parameter-free for industrial operators? (stretch goal, if I 
finish the previous three early) 
Alignment with Programme Objectives and Learning Outcomes:  
This thesis directly aligns with the programme's objective of "Designing Efficient Algorithms for Real-World 
Constraints." It demonstrates mastery by bridging two distinct fields: 
● Mathematical Modelling: By reformulating linear algebra operations (SVD) into signal processing operations 
(FFT/Convolution) to solve memory constraints. 
● High-Performance Computing: By bridging the gap between high-level prototyping (Python) and low-level 
embedded realization (C++), demonstrating how algorithmic complexity reduction (N^3 to N log N) enables 
advanced signal processing on constrained hardware. 
● Data Science: By applying these optimizations to a real-world predictive maintenance dataset (CWRU) to 
extract actionable features from noisy sensor data. 
 
Signature 
The student would like to make the following additional statements to the Board of Examiners regarding this thesis 
plan: (optional) 
Ensure that you: (Ensure that you check all) 


5 
DACS bachelor thesis plan Spring 2026 S2 per 21-11-2025 
 
☒ are familiar with the Education and Examination Regulations (EER) that are published on student portal, as is 
expected of each student 
☒ are familiar with the Rules and Regulations that are published on student portal, as is expected of each 
student 
☒ are familiar with the concept of plagiarism and will refrain from committing it 
☒ are aware of academic standards, in particular relating to proper citing 
☒ have filled out the complete form 
☒ have included a planning and/or attached a Gantt chart with a planning for your thesis 
☐ have collected the signatures of both examiners and if applicable, the external institute 
To avoid students starting too late with their thesis, the deadline for the thesis plans has been set by the thesis 
coordinator before some of the grades of the preceding semester have come in. Therefore, the possibility of getting 
conditional approval has been given.  
In separate, motivated requests to the Board of Examiners, dispensation from this rule can be requested for cases of 
hardship. Such motivated requests can be submitted to dacs-boe@maastrichtuniversity.nl and are accompanied by a 
study plan. 
☒ I understand that I must have attained 138 ECTS already for this bachelor programme, of which 60 ECTS have 
been obtained in year 1 and at least 40 ECTS in year 2. I declare that (check one of the following): 
 
☒ I have already obtained the required ECTS  
 
☐ I do not yet have the required number of ECTS, but expect that once the grades of the resits, 
project/KE@work/MaRBLe 2.0 that took place in the semester preceding the thesis semester come in, I will 
have enough ECTS. Hence, I’m submitting for conditional approval and understand that, if the expected ECTS 
are not obtained, any conditional approval of the thesis will be automatically withdrawn.  
 
☐ I do not have enough ECTS; but submitting this plan together with a motivated request for dispensation 
due to hardship and an individual study plan. 
 
Date: 
      
Student’s signature:      Andreas Binder 
Examiners 
There should be two thesis examiners that approve of this thesis plan. At least one of the examiners acts as a thesis 
supervisor. The examiners must be DACS staff members (lecturer, assistant, associate, or full professor) with a PhD 
degree, a uniform teaching qualification (UTQ) and are involved in the programme. See Rules and Regulations for 
additional conditions. Postdoctoral researchers can only act as second examiners as part of a training programme. 
The examiners have checked the form for the requirements in the EER and R&R and checked it with the ILOs. The 
examiners are also available in Maastricht for the bachelor conference indicated. 
Name proposed thesis examiner 1: Joel Karel 
 
Signature:  
 
 
Date of signing: 
14/1/2026


6 
DACS bachelor thesis plan Spring 2026 S2 per 21-11-2025 
 
       
 
 
 
 
 
       
 
 
 
      
Name proposed thesis examiner 2: 
 
 
Signature:  
 
 
Date of signing: 
Ralf Peeters 
 
 
 
 
 
 
 
 
 
14 January 2026 
       
 
 
 
 
 
       
 
 
 
      


