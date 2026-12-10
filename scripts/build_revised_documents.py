"""Legacy generator used only to regenerate the proposal and Chinese framework.

This is not part of the final experiment or final-report pipeline. Set
PROPOSAL_FONT_ROOT to the directory containing the Liberation Serif/Sans TTFs.
Set PROPOSAL_CJK_FONT to a Unicode CJK TTF; otherwise ArialUnicode.ttf is sought
inside PROPOSAL_FONT_ROOT. Final-report compilation uses report/IEEEtran.cls.
"""
from pathlib import Path
import json
import os
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, PageBreak, Image
from project_config import TITLE, PROTOCOL, DATASET_REVISION, MODEL_REVISION, refs

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/pdf'
_font_root=os.environ.get('PROPOSAL_FONT_ROOT')
if not _font_root:
    raise RuntimeError('Legacy proposal generation requires PROPOSAL_FONT_ROOT; see this module docstring.')
FONT_ROOT=Path(_font_root).expanduser()
for name,file in [('Body','LiberationSerif-Regular.ttf'),('Body-Bold','LiberationSerif-Bold.ttf'),('Body-Italic','LiberationSerif-Italic.ttf'),('Label','LiberationSans-Regular.ttf'),('Label-Bold','LiberationSans-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(FONT_ROOT/file)))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='Body-Bold',italic='Body-Italic',boldItalic='Body-Bold')
pdfmetrics.registerFont(TTFont('CJK',os.environ.get('PROPOSAL_CJK_FONT',str(FONT_ROOT/'ArialUnicode.ttf'))))
pdfmetrics.registerFontFamily('CJK',normal='CJK',bold='CJK',italic='CJK',boldItalic='CJK')
INK=colors.HexColor('#172c3b');MUTED=colors.HexColor('#53606c');RULE=colors.HexColor('#c5cdd4')

class Builder:
    def __init__(self,cn=False):
        self.cn=cn;self.size=A4 if cn else letter;self.width=self.size[0]-108
        font='CJK' if cn else 'Body'
        self.styles={
            'body':ParagraphStyle('body',fontName=font,fontSize=10.1 if cn else 10.3,leading=15.2 if cn else 13.4,
                                  wordWrap='CJK' if cn else None,alignment=0 if cn else TA_JUSTIFY,spaceAfter=6.5,textColor=INK),
            'h':ParagraphStyle('h',fontName=font if cn else 'Label-Bold',fontSize=13.5 if cn else 12,leading=19 if cn else 15,
                               spaceBefore=6,spaceAfter=7,keepWithNext=True,textColor=INK,wordWrap='CJK' if cn else None),
            'sub':ParagraphStyle('sub',fontName=font if cn else 'Body-Bold',fontSize=10.6,leading=15 if cn else 13.3,
                                 spaceBefore=4,spaceAfter=4,keepWithNext=True,wordWrap='CJK' if cn else None),
            'title':ParagraphStyle('title',fontName=font if cn else 'Body-Bold',fontSize=17.5 if cn else 17.2,leading=24 if cn else 20.5,
                                   alignment=0 if cn else TA_CENTER,spaceAfter=8,wordWrap='CJK' if cn else None,textColor=INK),
            'meta':ParagraphStyle('meta',fontName=font if cn else 'Label',fontSize=8.8,leading=12,alignment=0 if cn else TA_CENTER,
                                  spaceAfter=10,textColor=MUTED,wordWrap='CJK' if cn else None),
            'caption':ParagraphStyle('caption',fontName=font,fontSize=8.5 if cn else 8.8,leading=12 if cn else 10.8,
                                     spaceAfter=7,textColor=MUTED,wordWrap='CJK' if cn else None),
            'cell':ParagraphStyle('cell',fontName=font,fontSize=9 if cn else 9.3,leading=13.3 if cn else 11.7,wordWrap='CJK' if cn else None),
            'ref':ParagraphStyle('ref',fontName='Body',fontSize=9.0,leading=11.1,leftIndent=17,firstLineIndent=-17,spaceAfter=5),
        }
        self.story=[];self.text=[]
    def p(self,text,kind='body'):
        self.story.append(Paragraph(text,self.styles[kind]));self.text.append(text)
    def h(self,text):self.p(text,'h')
    def sub(self,text):self.p(text,'sub')
    def br(self):self.story.append(PageBreak())
    def table(self,rows,ratios):
        t=Table([[Paragraph(str(c),self.styles['cell']) for c in r] for r in rows],
                colWidths=[self.width*x/sum(ratios) for x in ratios],hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#edf1f4')),('LINEABOVE',(0,0),(-1,0),.65,INK),
                              ('LINEBELOW',(0,0),(-1,0),.4,RULE),('LINEBELOW',(0,-1),(-1,-1),.65,INK),
                              ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
                              ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
        self.story.extend([t,Spacer(1,7)]);self.text.extend(' | '.join(str(c) for c in r) for r in rows)
    def image(self,name,width=None):
        width=width or self.width
        p=ROOT/'assets'/name;iw,ih=ImageReader(str(p)).getSize()
        self.story.append(Image(str(p),width=width,height=width*ih/iw))
    def bibliography(self):
        for i,(entry,url,label) in enumerate(refs,1):
            text=f'[{i}] {entry}'
            if label:
                text+=f' <link href="{escape(url)}" color="#245f82">{escape(label)}</link>.'
            self.p(text,'ref')
    def build(self,name,header,transcript):
        def page(canvas,doc):
            canvas.saveState();canvas.setFillColor(MUTED);canvas.setStrokeColor(RULE);canvas.setLineWidth(.45)
            canvas.setFont('CJK' if self.cn else 'Label',8)
            canvas.drawString(54,self.size[1]-30,header)
            canvas.line(54,self.size[1]-40,self.size[0]-54,self.size[1]-40)
            canvas.line(54,40,self.size[0]-54,40)
            canvas.drawString(54,26,'EuroSAT | brightness and saturation robustness')
            canvas.drawRightString(self.size[0]-54,26,str(doc.page));canvas.restoreState()
        dest=OUT/name;OUT.mkdir(parents=True,exist_ok=True)
        doc=SimpleDocTemplate(str(dest),pagesize=self.size,leftMargin=54,rightMargin=54,topMargin=54,bottomMargin=54,
                             title=TITLE if not self.cn else 'EuroSAT Detailed Research Framework',author='')
        doc.build(self.story,onFirstPage=page,onLaterPages=page)
        (ROOT/'analysis'/transcript).write_text('\n\n'.join(self.text))
        return dest

def inputs():
    old=json.loads((ROOT/'analysis/preliminary_results.json').read_text())
    cnn=json.loads((ROOT/'analysis/cnn_pilot/results.json').read_text())
    return old,cnn

def handoff_inputs():
    folder=ROOT/'verification'
    cloud=json.loads((folder/'cloud_verification.json').read_text())
    local=json.loads((folder/'local_verification.json').read_text())
    projection=json.loads((folder/'compute_projection.json').read_text())
    return cloud,local,projection


def pilot_accuracy(cnn,kind,factor):
    return next(r['accuracy'] for r in cnn['pilot_conditions']
                if r['condition']==kind and r['factor']==factor)


def build_proposal():
    old,cnn=inputs();b=Builder()
    cloud,local,projection=handoff_inputs()
    clean=next(r for r in cnn['pilot_conditions'] if r['condition']=='clean')
    bench={r['regime']:r for r in cnn['benchmark']}
    b.p('Effects of Brightness and Color Augmentation on<br/>Satellite Image Classification Robustness','title')
    b.p('DATASCI 507 - Individual Python Project Proposal','meta')
    b.h('1. Overview')
    b.p('This project asks whether training-time brightness and saturation augmentation improves the robustness of satellite-image classification, which land-cover classes benefit, and whether robustness gains reduce clean-image accuracy. It uses EuroSAT RGB [1], the pinned Hugging Face dataset [2], and the ImageNet-pretrained ResNet-18 [4] weights from Hugging Face [3], with a ten-class output.')
    b.p('Brightness is motivated by illumination variability: REOBench links changes in sun angle to radiometric instability [5]. Saturation provides a simple, reproducible probe of chromatic dependence. It is not a physical simulation of haze or sensor changes. These two controlled transformations allow a feasible experiment separating sensitivity, class differences, and clean-versus-transformed trade-offs.')
    b.p('<b>RQ1:</b> How does performance vary with brightness and saturation?<br/><b>RQ2:</b> Which land-cover classes are most sensitive?<br/><b>RQ3:</b> Does augmentation improve performance within and beyond its training ranges, and at what clean-accuracy cost? Improvement is a hypothesis; null or negative results remain informative.')
    b.p('<b>Expected insight:</b> I expect the class-level sensitivity curves to show whether photometric augmentation improves robustness beyond its training range or mainly shifts errors among land-cover classes.')
    b.h('2. Prior Work')
    b.p('<b>Classification and representations.</b> Helber et al. reported 98.57% overall accuracy in their EuroSAT benchmark [1]. Their split differs from ours, so we treat this as context rather than a target. ResNet [4] enables transfer learning. SatMAE [6] uses temporal and multispectral masked pretraining, while RemoteCLIP [7] learns remote-sensing vision-language representations. These advances motivate studying reliability alongside accuracy; retraining foundation models is outside this project.')
    b.p('<b>Robustness and augmentation.</b> Mei et al. survey and benchmark natural and adversarial robustness in remote-sensing classification and detection [8]. REOBench evaluates Earth-observation foundation models across six tasks and twelve corruptions [5]. Common-corruption benchmarks [9] separate clean accuracy from robustness, and AugMix [10] motivates training-time augmentation. These works establish relevant evaluation approaches without determining the outcome of this narrower RGB classification experiment.')
    b.p('<b>Contrary evidence and method choice.</b> Willbo et al. found EO segmentation networks generally more sensitive to texture than color distortions [11]. This cautions against assuming a large color-augmentation benefit in classification. Shortcut learning [12] motivates sensitivity tests but cannot be diagnosed from one accuracy drop. Candidate approaches include photometric augmentation, richer mixed augmentation, input color normalization, multispectral inputs, and domain-specific pretraining. I select two photometric operations with one fixed backbone to isolate the training intervention within a course-scale budget. The contribution is a reproducible class-level comparison of clean accuracy and robustness within and beyond the training ranges.')
    b.br()

    b.h('3. Preliminary Results')
    b.sub('3.1 Data understanding and challenges')
    b.p('The Hugging Face mirror [2] follows the Google Research split definitions associated with Neumann et al. [13]: 16,200 train, 5,400 validation, and 5,400 test images. All 21,600 downloaded train/validation images decoded as 64 x 64 RGB, with no missing labels/images, repeated IDs, or exact pixel duplicates within or between these splits. Train classes range from 1,195 (Pasture) to 1,863 (Residential). Test images remain undownloaded and unevaluated.')
    b.p('<b>Potential challenges:</b> upsampling to 224 x 224 adds no spatial information; JPEG artifacts, high-brightness clipping, near-duplicates, spatial dependence, and local compute constraints may affect interpretation. Exact-hash checks do not exclude spatial or near-duplicate leakage. Test overlap will be audited before final evaluation.')
    b.sub('3.2 Executed RGB and CNN pilots')
    b.p('The existing RGB baseline used 30 mean/standard-deviation features, training-only StandardScaler, and L2 multinomial logistic regression (C=1, seed 507). On all 5,400 validation images, accuracy was 71.54% and macro-F1 0.701; brightness 0.5 reduced accuracy to 21.59%, and grayscale to 34.48%.')
    b.p(f'A plain ResNet-18 pilot fully fine-tuned the HF weights for two epochs on 2,000 train images (200/class), using 1,000 validation images (100/class). Subset seeds were 507/508; training seed was 507. The selected epoch was {cnn["selected_epoch"]}, with clean accuracy <b>{100*clean["accuracy"]:.2f}%</b> and macro-F1 <b>{clean["macro_f1"]:.3f}</b>. Its training and validation sizes differ from the RGB baseline; this pilot does not measure augmentation benefit.')
    b.p(f'On this 1,000-image validation subset after two training epochs, accuracy was {100*pilot_accuracy(cnn,"brightness",0.5):.1f}% at brightness 0.5 versus {100*pilot_accuracy(cnn,"brightness",1.25):.1f}% at 1.25, and {100*pilot_accuracy(cnn,"saturation",0.0):.1f}% at saturation 0 versus {100*pilot_accuracy(cnn,"saturation",1.5):.1f}% at 1.5. Dimming and desaturation were substantially more damaging than brightening and increased saturation.')
    b.table([['Epoch','Training time','Validation time','Clean accuracy','Peak RSS'],*[[str(r['epoch']),f'{r["train_seconds"]:.1f} s',f'{r["validation_seconds"]:.1f} s',f'{100*r["accuracy"]:.2f}%',f'{r["peak_process_rss_gib"]:.2f} GiB'] for r in cnn['epochs']]], [0.6,1.05,1.05,1.05,0.9])
    b.p(f'Pilot hardware: Apple M5 CPU, four threads, batch 32, FP32. Peak RSS includes data and allocations. Post-warm-up steps averaged {bench["partial"]["mean_step_seconds"]:.3f} s (partial) and {bench["full"]["mean_step_seconds"]:.3f} s (full); full tuning is feasible. Convolution/backpropagation at 224 x 224 dominates compute. '
        f'Compute plan: the CPU pilot projects {cloud["compute_projection_from_M5_cpu_pilot"]["hours_total_cpu"]:.1f} hours for six ten-epoch runs plus final validation/test evaluation. MPS, unavailable in the pilot\'s execution environment, is available on the local machine: measured training/validation throughput from a 200/200-image, one-epoch smoke pair gives a rough linear estimate of {projection["hours_total_mps_smoke_projection"]:.1f} hours. Plan all six runs on MPS with overnight contingency; setup, I/O, analysis, and sustained thermal effects are not included.')
    b.image('revised_preliminary_analysis.png')
    b.p('<b>Figure 1.</b> (a) Stacked counts for the 16,200 train and 5,400 validation images. (b) ResNet-18 plain pilot sensitivity, using 2,000 training and 1,000 validation images. Transformations are applied separately; factor 1 is unchanged. These are validation results, not final test results or evidence of augmentation benefit.','caption')
    b.br()

    b.h('4. Project Deliverables and Experimental Plan')
    b.sub('4.1 Fixed model and paired training')
    b.p('Use the pinned HF dataset [2] and pretrained model [3]. Replace the final layer with ten outputs and fully fine-tune all parameters in both regimes. All pretrained tensors are strictly loaded before replacing the classifier. Full fine-tuning permits low-level feature adaptation under both training regimes.')
    b.p('Both regimes use cross-entropy, Adam (initial learning rate 0.0001), batch 32, at most ten epochs, and checkpoint selection by clean validation macro-F1. Apply photometric changes at native resolution, resize bilinearly to 224 x 224, then apply the same ImageNet normalization. No geometric augmentation is used. For each seed (507, 508, 509), pair initialization, training order, and budget; use a separate seed-only sample-order generator and derive augmentation factors from (seed, epoch, image index).')
    b.p('The plain regime uses no photometric change; the augmented regime samples brightness from U[0.75, 1.25] and then saturation from U[0.5, 1.5] for each training image.')
    b.p('A shared Pillow function implements brightness then saturation in training and evaluation, avoiding operation-order differences. In the full-tuning design BatchNorm statistics update during training and remain fixed during evaluation. If a separate freezing ablation is later attempted, frozen blocks must be reset to eval after model.train().')
    b.sub('4.2 Evaluation and uncertainty')
    b.table([['Group','Separate brightness factors','Separate saturation factors'],['Clean','1 (unchanged)','1 (unchanged)'],['In-range boundaries','0.75, 1.25','0.5, 1.5'],['Out-of-range','0.5, 1.5','0, 2.0']], [1.1,1.55,1.6])
    b.p('Evaluate all nine conditions on the same held-out images. Report accuracy, macro-F1, per-class recall, and paired augmented-minus-plain differences. Present clean accuracy, the four-condition in-range mean, and the four-condition out-of-range mean separately; the eight-condition mean is secondary. Boundary conditions test whether gains hold at the edge of the training range. We weight conditions equally because real-world frequencies are unknown.')
    b.p('For each group, report seed results and mean +/- standard deviation. Use 2,000 paired image-ID bootstrap replicates and percentile 95% intervals for the mean accuracy difference: retain both regimes, all conditions, and the three fixed seeds for each sampled ID, average within group and across seeds, then difference. The interval conditions on fitted models; seed variation is reported separately. Spatial dependence may make image-ID intervals optimistic. Keep checkpoints and protocol fixed before test evaluation.')
    b.p('For brightened images, report channel fractions with raw x*b > 255 and newly clipped channels (x < 255 and x*b > 255), by class. Counting output values equal to 255 alone confounds existing saturation and rounding. Clipping rates show how much information brightening removes, which helps interpret losses at factor 1.5.')
    b.p('<b>Optional extensions, not core commitments:</b> brightness-only and saturation-only ablations (six additional runs). Risser et al. describe blue-veiled EuroSAT images [14]; a training-fitted HSV candidate-group analysis would require manual validation and a frozen rule before test use. This analysis is exploratory.')
    b.br()

    b.h('4.3 Sub-goals and successful outputs')
    b.p('<b>SG1 - Data audit and RGB baseline:</b> completed; retain counts, hashes, code, and measured outputs.<br/><b>SG2 - CNN feasibility:</b> completed at pilot scale; save subset IDs, weights provenance, epoch metrics, resource measurements, and pilot predictions.<br/><b>SG3 - Controlled training:</b> train six full-data CNNs (two regimes x three seeds), preserving paired settings.<br/><b>SG4 - Evaluation:</b> generate nine-condition results, separate range-group summaries, paired intervals, class heatmaps, confusion matrices, and clipping rates.<br/><b>SG5 - Reproducibility and report:</b> publish an executable GitHub repository with dependencies, configurations, README, seeds, dataset/model revisions, and results; submit a 2-5 page IEEE-format PDF plus a TXT containing the repository URL.')
    b.sub('4.4 Course tools, GenAI, and limitations')
    b.p('Course connections are explicit: OOP/iterators/assertions (Weeks 3-4) support Dataset and audits; perf_counter (Week 4-2) measures runtime; NumPy sampling with replacement (Week 5-2) supports bootstrap; scikit-learn (Week 6) supports the baseline; Pandas groupby/pivot and Matplotlib/Seaborn (Weeks 8-9) produce result tables and heatmaps; gradients/optimization and validation/augmentation regularization (Weeks 11-1/11-2) support training; CNNs, DataLoader, image transforms, and pretrained models (Weeks 11-2/12-2) support the pipeline. ResNet-specific and robustness methods are project extensions.')
    b.p('I set the research direction and made the final decisions on the experimental pipeline, literature selection, analysis plan, and timeline. GenAI tools served as assistants under my supervision: Codex helped with topic refinement, literature lookup, preliminary  code drafting, pilot execution, and manuscript drafting; Claude reviewed the proposal, recommended literature, and drafted and cloud-verified the final-experiment scripts. I have reviewed the code, pilot outputs, citations, and manuscript, and will repeat these checks before the final submission, following course policy and U-M guidance [15].')
    b.p('Conclusions will be limited to controlled RGB transformations. Severe clipping/grayscale can remove useful information; random patch splits cannot establish geographic transfer, and spatial dependence can narrow image-level bootstrap intervals. Null results are valid. The core combined-augmentation design does not attribute benefits to either operation individually.')
    b.h('5. Timeline')
    b.p('The 42-hour budget spans the Nov. 10 release to the Dec. 10 deadline; Weeks 1–2 cover completed proposal-stage work.')
    b.table([['Stage and dates (2026)','Milestone','Hours'],
             ['Weeks 1–2: Nov. 10–24','Topic, data audit, RGB baseline, verified literature, CNN pilot and script verification, proposal submission (SG1–SG2, completed)','14'],
             ['Week 3: Nov. 25–Dec. 1','SG3: six paired MPS runs; validation analysis; freeze protocol (Thanksgiving buffer)','11'],
             ['Week 4: Dec. 2–6','SG4: single test evaluation, intervals, class heatmaps, clipping; draft Method and Results','9'],
             ['Week 5: Dec. 7–10','SG5: Introduction, Abstract, Conclusion; IEEE formatting; repository verification; submit by Dec. 10','8']], [1.3,2.8,.4])
    b.p('Proposal deadline: Nov. 24, 23:59. Completed refers to SG1–SG2 preparation.','caption')
    b.br();b.h('References');b.bibliography()
    return b.build('EuroSAT_Project_Proposal.pdf','DATASCI 507 / PROJECT PROPOSAL','proposal_text.txt')

def build_framework():
    old,cnn=inputs();b=Builder(cn=True)
    cloud,local,projection=handoff_inputs()
    clean=next(r for r in cnn['pilot_conditions'] if r['condition']=='clean')
    bench={r['regime']:r for r in cnn['benchmark']}
    b.p('卫星图像分类项目详细研究框架','title');b.p(TITLE,'meta')
    b.p('本框架与修订后的 proposal 共用实验配置和文献。已完成的是数据审查、RGB 基线、ResNet-18 小规模 pilot 及资源测量；完整六模型对照与最终测试尚未执行。')
    b.h('1 题目与核心研究问题')
    b.p('中文题目：亮度与颜色增强对卫星图像分类稳健性的影响。颜色只指饱和度。核心问题是：训练时加入亮度与饱和度增强，能否改善不同土地类别在受控变化下的表现，尤其是超出训练增强范围的变化？这种改善是否伴随原始图像准确率下降？')
    b.table([['问题','比较','证据'],['RQ1 敏感性','原始图像与不同强度变化','两类性能曲线、相对原始性能变化。'],['RQ2 类别差异','十个类别在相同条件下的变化','逐类召回率热力图、混淆矩阵与案例。'],['RQ3 收益与代价','同一模型的普通训练与增强训练','原始、范围内、范围外的配对差值及区间。']], [1,1.5,2.1])
    b.sub('1.1 为什么选择这两个变量')
    b.p('REOBench 将太阳角度引起的亮度变化作为遥感扰动讨论 [5]。饱和度作为可复现的颜色依赖探针，用于检验模型对颜色变化的敏感性。这类变换不能等同于真实雾霾或传感器偏差。')
    b.p('Willbo 等发现遥感分割网络通常对纹理比对颜色更敏感 [11]。增强是否改善本项目的分类表现，需要用实验检验。')
    b.sub('1.2 核心范围与成功标准')
    b.p('一个数据集 EuroSAT RGB；一个 ImageNet 预训练 ResNet-18；两种训练方式；三个种子 507、508、509。核心实验采用全量微调，不加入几何增强。只要用公平、可复现的结果回答三个问题，即使没有收益或存在代价，也算有效研究。')
    b.p('研究主线：数据审查 → 基线与 CNN pilot → 冻结配置 → 六次配对训练 → 九条件评价 → 范围内外、类别与原始性能的分析 → IEEE 报告和可复现仓库。')
    b.br()

    b.h('2 已完成的数据与模型预实验')
    b.p('HF 数据镜像 timm/eurosat-rgb [2] 采用 Google Research / Neumann 等 [13] 的 60%/20%/20% 划分。数据版本 '+DATASET_REVISION+'。训练 16,200 张、验证 5,400 张已检查；测试 5,400 张数量来自数据卡，尚未下载或评价。')
    b.p('21,600 张均为可解码的 64 × 64 RGB 图像，无缺失图像/标签、重复 ID 或完全相同的解码像素。训练与验证间无这些重叠；近似重复和空间相关仍未排除。训练类别数量为 1,195-1,863，比例约 1.56:1。')
    b.sub('2.1 两个真实基线的区别')
    b.p('RGB 逻辑回归：整图加四象限 RGB 均值/标准差共 30 特征；StandardScaler 只在训练集拟合；C=1、最多 1,500 次迭代。使用全部训练/验证划分，原始验证准确率 71.54%、Macro-F1 0.701；亮度 0.5 时为 21.59%，灰度时为 34.48%。')
    b.p(f'ResNet-18 pilot：HF 权重 [3] 完整匹配后，改为十类输出并全量微调。每类抽 200 张训练、100 张验证，共 2,000/1,000 张；抽样种子 507/508，训练种子 507；两轮后按验证 Macro-F1 选择第 {cnn["selected_epoch"]} 轮。原始准确率 {100*clean["accuracy"]:.2f}%，Macro-F1 {clean["macro_f1"]:.3f}。与 RGB 基线的训练规模和验证样本不同，不能据此声称公平的模型胜负。')
    b.p(f'在训练两轮后的 1,000 张验证子集上，亮度 0.5 与 1.25 的准确率分别为 {100*pilot_accuracy(cnn,"brightness",0.5):.1f}% 与 {100*pilot_accuracy(cnn,"brightness",1.25):.1f}%；饱和度 0 与 1.5 分别为 {100*pilot_accuracy(cnn,"saturation",0.0):.1f}% 与 {100*pilot_accuracy(cnn,"saturation",1.5):.1f}%。初步发现是变暗与去饱和的损失更大；尚不能判断训练增强的收益。')
    b.table([['轮次','训练耗时','验证耗时','原始准确率','峰值进程 RSS'],*[[str(r['epoch']),f'{r["train_seconds"]:.1f} 秒',f'{r["validation_seconds"]:.1f} 秒',f'{100*r["accuracy"]:.2f}%',f'{r["peak_process_rss_gib"]:.2f} GiB'] for r in cnn['epochs']]], [.5,1,1,1,1.4])
    b.p(f'设备为 Apple M5 CPU，四线程，batch 32，FP32；该 CPU pilot 运行时沙盒无法访问 MPS，现已在沙盒外验证 MPS 可用。批处理基准在一次预热后计时三次参数更新：部分冻结 {bench["partial"]["mean_step_seconds"]:.3f} 秒/批，全量 {bench["full"]["mean_step_seconds"]:.3f} 秒/批。RSS 是 10 毫秒间隔采样的进程常驻内存，包含数据与缓存，不是 GPU 显存。测时支持采用全量微调，并不证明它的准确率优于冻结。')
    b.image('cnn_pilot_sensitivity.png')
    b.p('图 1 已选 pilot checkpoint 在同一批 1,000 张验证图像上的九条件结果；没有增强组，也没有测试集结果。原始数据、子集 ID、预测和日志位于 analysis/cnn_pilot。','caption')
    b.br()

    b.h('3 固定的配对实验协议')
    b.table([['设置','两组共同规则'],['数据与模型','保留固定 HF 划分与权重版本；测试前审查重叠，固定排除规则。'],['预处理','原始 64 × 64 上做光度处理，再双线性缩放到 224 × 224；使用相同 ImageNet 均值/标准差。'],['训练','所有参数均训练；Cross-entropy、Adam、学习率 0.0001、batch 32、最多十轮。'],['模型选择','原始验证图像的 Macro-F1；每组采用相同规则。'],['配对','种子 507/508/509；相同初始化、样本顺序、预算；采样和增强使用独立随机数状态。'],['几何处理','核心实验不加入裁剪、旋转或翻转等几何增强。']], [1,4])
    b.sub('3.1 两组唯一主要差异')
    b.p('普通组不改变光度。增强组每次独立抽取亮度 b~U[0.75,1.25]、饱和度 s~U[0.5,1.5]。正式训练与评价共用 scripts/protocol_utils.py 中的 photometric：Pillow Brightness 后接 Color，固定先后顺序。增强系数按 (seed, epoch, index) 派生，与样本顺序随机数独立，不受 worker 请求顺序影响。原 pilot 文件保持不变。')
    b.p('全量微调时，BatchNorm 在训练模式更新统计量，在验证/测试时 eval。若可选消融保留部分冻结，则每次 model.train() 后都需要把冻结模块重新 eval；requires_grad=False 本身不能冻结 running stats。')
    b.sub('3.2 九条件与两个范围分组')
    b.table([['条件组','亮度系数','饱和度系数'],['原始','1','1'],['范围内边界','0.75、1.25','0.5、1.5'],['范围外','0.5、1.5','0、2.0']], [1.25,1.5,1.5])
    b.p('亮度、饱和度在测试时分别变化，不做联合网格。每个模型评价原始加八种变化，共九个条件；六模型共 54 次模型-条件评价。训练时两种增强组合应用，因此核心设计不能独立归因于某一种增强。')
    b.p('范围内条件正好是增强区间边界。它们不代表独立的新扰动类型，增强占优也并非必然。范围外评价用于检验系数外推，仍然不能推论到所有真实环境变化。所有规则在最终测试前固定。')
    b.br()

    b.h('4 指标、统计分析与解释')
    b.table([['指标','用途'],['Accuracy / Macro-F1','总体正确率与逐类等权 F1。每个条件均报告。'],['Per-class recall','每个真实类别中被正确分类的比例；绘制 10 × 8 变化热力图。'],['原始性能差','同一原始图像上 A_aug - A_plain，以百分点报告。'],['范围内平均差','四个范围内边界条件等权平均后比较两组。'],['范围外平均差','四个范围外条件等权平均后比较两组。'],['八条件平均差','作为次要摘要量，避免混合摘要掩盖范围差异。']], [1.3,3.7])
    b.sub('4.1 配对比较与 bootstrap')
    b.p('报告三种子的独立结果、均值、标准差。对范围内和范围外的主要准确率差，使用 2,000 次图像 ID 配对 bootstrap，计算百分位 95% 区间。同一 ID 在两组、三个固定种子、全部条件下的预测一并保留；先对目标条件组和种子取平均，再算差值。不要把八种变化当成八个独立样本。')
    b.p('区间反映固定已训练模型下的图像抽样不确定性；种子标准差单独描述训练随机性。图像间的地理相关可能使独立 ID bootstrap 过于乐观，需要在局限性中说明。')
    b.sub('4.2 裁剪比例使用输入定义')
    clips=cnn['clipping_full_validation']
    for r in clips:
        b.p(f'在全部 5,400 张验证图像中，亮度 {r["brightness"]} 时 raw x*b>255 的通道比例为 {100*r["raw_over_range_channel_fraction"]:.3f}%，其中原始 x<255 且放大后越界的新增比例为 {100*r["newly_over_range_channel_fraction"]:.3f}%。原始 255 通道占比为 {100*r["original_255_channel_fraction"]:.3f}%。')
    b.p('后续按类别、条件重复测量。只数输出等于 255 的值会混入原始饱和值与取整；像素级“任一通道裁剪”和通道级比例也应区分。裁剪比例能帮助解释，不足以把信息损失与模型不稳健的影响完全因果分离。')
    b.sub('4.3 主要表图与结论写法')
    b.p('主表同时列原始、范围内、范围外表现和增强差值；两条变化曲线显示种子波动；类别热力图与固定条件混淆矩阵解释错误。若范围内改善而范围外不改善，结论应是有限范围的收益；若原始准确率下降，应如实描述代价。任何结果均不能单独证明模型“只看颜色”。')
    b.br()

    b.h('5 文献、课程对应与报告写作')
    b.sub('5.1 Prior Work 的逻辑')
    b.p('任务与模型：[1] EuroSAT、[4] ResNet；遥感表示：[6] SatMAE、[7] RemoteCLIP；稳健性：[8] Mei 综述、[5] REOBench、[9] 普通腐化基准；增强方法：[10] AugMix；反向证据：[11] 颜色/纹理研究；解释边界：[12] shortcut learning。98.57% 是原研究报告值，不称为精度天花板。')
    b.p('可行路线包括光度增强、混合增强、颜色归一化、多光谱输入和遥感预训练。本项目选定变量较少的方案；引用这些研究不代表承诺复现所有方法，也不声称亮度或颜色稳健性从未有人研究。')
    b.sub('5.2 Lecture 与项目对应')
    b.table([['课件','项目用法'],['Week 3-2 / 4-1','OOP、迭代器、assert：Dataset 封装、数据审查断言。'],['Week 4-2，PDF 第 8 页','time.perf_counter：真实训练和验证计时。'],['Week 5-2，第 23 页','有放回随机抽样：配对 bootstrap 的抽样操作。'],['Week 6-2','scikit-learn 和模型保存：逻辑回归基线及结果持久化。'],['Week 8 / 9-2','Pandas groupby/pivot、Matplotlib、Seaborn：结果汇总、曲线和热力图。'],['Week 11-1 / 11-2','损失、梯度、优化、三份划分与 early stopping；增强作为正则化。'],['Week 11-2 / 12-2','DataLoader；CNN、图像 transforms、预训练权重。']], [1.5,3.5])
    b.p('交叉熵到十类分类、ResNet-18 的具体结构、范围外稳健性与 bootstrap 推断是项目扩展；不把它们全部表述成课堂已完整讲授的方法。')
    b.sub('5.3 文稿结构与 GenAI')
    b.p('Proposal 保持六部分：Overview、Prior Work、Preliminary Results、Project Deliverables、Timeline 和 References。正文包含实测 CNN 与 sub-goals，总页数限制为 2-5 页。')
    b.p('最终报告采用 IEEE 模板，按 Abstract、Introduction、Method、Results、Conclusion 组织，并使用实际结果填入摘要。')
    b.p('我确定了研究方向，并就实验流程、文献选择、分析计划和时间安排作出最终决策。生成式 AI 工具在我的监督下提供辅助：Codex 协助了选题细化、文献检索、初步代码起草、pilot 运行和文稿起草；Claude 审查了 proposal、推荐文献，并起草和云端验证了正式实验脚本。我已检查代码、pilot 输出、引用和文稿，并将在最终提交前再次进行这些检查，遵循课程政策与 U-M 指引 [15]。')
    b.br()

    b.h('6 子目标、可选扩展与时间表')
    b.table([['子目标','完成标准与状态'],['SG1 数据与 RGB 基线','已完成；保存审查结果、哈希和基线指标。'],['SG2 CNN pilot','已完成小规模实验；保存子集 ID、预训练来源、耗时、RSS、checkpoint 和预测。'],['SG3 六模型训练','待执行；完整训练集，两方式 × 三种子，固定配对配置。'],['SG4 九条件分析','待执行；原始/范围内/范围外、逐类、区间与裁剪比例。'],['SG5 报告与仓库','最终 IEEE PDF 2-5 页；可运行 GitHub 仓库；提交仓库 URL 的 TXT。']], [1.25,3.75])
    b.sub('6.1 可选扩展与不采用的做法')
    b.p('单因素消融仅列为 stretch：亮度-only 与饱和度-only 各三种子，额外六次训练。Blue-veil 分析参考 Risser 等 [14]，只作为探索性候选分组：在训练数据拟合 HSV 规则/聚类，人工抽查后冻结规则，再应用于验证/测试。不能假定本划分的比例就是论文的约 3%，也不能把自动聚类当作大气原因的真实标签。')
    b.p('不合并其他 EuroSAT-C 镜像的数据划分。保持当前分区，避免来源混用与重叠；不据单个镜像缺少某类变化，就声称所有已有基准都没有研究该问题。')
    b.p('42 小时预算覆盖 11 月 10 日发布至 12 月 10 日截止；第 1–2 周对应已完成的 proposal 阶段工作。')
    b.table([['阶段与日期（2026）','任务','预算'],
             ['第 1–2 周：11/10–11/24','选题、数据审查、RGB 基线、文献核验、CNN pilot 与脚本验证、proposal 提交（SG1–SG2 已完成）。','14 小时'],
             ['第 3 周：11/25–12/1','SG3：六次配对 MPS 运行；验证集分析；冻结协议（感恩节缓冲）。','11 小时'],
             ['第 4 周：12/2–12/6','SG4：一次测试集评价、区间、类别热力图与裁剪；起草 Method 和 Results。','9 小时'],
             ['第 5 周：12/7–12/10','SG5：Introduction、Abstract、Conclusion；IEEE 排版；仓库验证；12/10 前提交。','8 小时']], [1.35,2.95,.7])
    b.p('Proposal 截止时间：11 月 24 日 23:59；“已完成”指 SG1–SG2 准备工作。','caption')
    b.p(f'算力预算：从 M5 CPU pilot 外推，六次十轮训练及最终验证/测试评价约 {cloud["compute_projection_from_M5_cpu_pilot"]["hours_total_cpu"]:.1f} 小时。现用本机 MPS 冒烟对照（200 张训练、200 张验证、单种子、每组一轮）的实测吞吐线性外推，约 {projection["hours_total_mps_smoke_projection"]:.1f} 小时；这是粗略计划值，不含加载、分析和长时热降频。正式六次运行计划统一使用 MPS，并预留通宵时间。')
    b.p('本机 MPS 上两次相同 plain 冒烟命令的 checkpoint SHA256 一致，仅支持该配置的逐位复现。两组样本顺序一致，九条件评价与 bootstrap 已跑通；单种子子集只用于检查代码，不作为增强有效的研究证据。原始记录在 verification/local_verification.json。')
    b.p('总预算 42 小时，截止日期 2026 年 12 月 10 日。训练、评价、制图和运行日志分开记录；若调整配置，必须先于最终测试并同步两份文稿和配置文件。')
    b.p('可复现入口：scripts/prepare_preliminary.py（原 RGB 基线）；scripts/resnet_pilot.py（原始 CNN pilot）；scripts/train.py、evaluate.py、analyze.py（正式流程）；scripts/project_config.py（统一协议与文献）；analysis/cnn_pilot/results.json（原始数值）；analysis/cnn_pilot/subset_ids.json（子集 ID）。','caption')
    b.br();b.h('7 参考文献与数据来源');b.bibliography()
    return b.build('EuroSAT_Detailed_Research_Framework_CN.pdf','DATASCI 507 | EuroSAT 修订研究框架','detailed_framework_text.txt')

if __name__=='__main__':
    print(build_proposal());print(build_framework())
    (ROOT/'analysis/protocol.json').write_text(json.dumps(PROTOCOL,indent=2))
    (ROOT/'analysis/verified_references.json').write_text(json.dumps([{'number':i,'entry_html':e,'url':u} for i,(e,u,l) in enumerate(refs,1)],indent=2))
