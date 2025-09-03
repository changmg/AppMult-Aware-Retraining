/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Mon Sep  1 20:14:17 2025
/////////////////////////////////////////////////////////////


module mult_8x8_seq ( clk, in, w, out );
  input [7:0] in;
  input [7:0] w;
  output [15:0] out;
  input clk;
  wire   n178, n179, n180, n181, n182, n183, n184, n185, n186, n187, n188,
         n189, n190, n191, n192, n193, n194, n195, n196, n197, n198, n199,
         n200, n201, n202, n203, n204, n205, n206, n207, n208, n209, n210,
         n211, n212, n213, n214, n215, n216, n217, n218, n219, n220, n221,
         n222, n223, n224, n225, n226, n227, n228, n229, n230, n231, n232,
         n233, n234, n235, n236, n237, n238, n239, n240, n241, n242, n243,
         n244, n245, n246, n247, n248, n249, n250, n251, n252, n253, n254,
         n255, n256, n257, n258, n259, n260, n261, n262, n263, n264, n265,
         n266, n267, n268, n269, n270, n271, n272, n273, n274, n275, n276,
         n277, n278, n279, n280, n281, n282, n283, n284, n285, n286, n287,
         n288, n289, n290, n291, n292, n293, n294, n295, n296, n297, n298,
         n299, n300, n301, n302, n303, n304, n305, n306, n307, n308, n309,
         n310, n311, n312, n313, n314, n315, n316, n317, n318, n319, n320,
         n321, n322, n323, n324, n325, n326, n327, n328, n329, n330, n331,
         n332, n333, n334, n335, n336, n337, n338, n339, n340, n341, n342,
         n343, n344, n345, n346, n347, n348, n349, n350, n351, n352, n353,
         n354, n355, n356, n357, n358, n359, n360, n361, n362, n363, n364,
         n365, n366, n367, n368, n369, n370, n371, n372, n373, n374, n375,
         n376, n377, n378, n379, n380, n381, n382, n383, n384, n385;
  wire   [7:0] in_reg;
  wire   [7:0] w_reg;

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[6]  ( .D(n198), .CLK(clk), .QN(in_reg[6])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n195), .CLK(clk), .QN(in_reg[3])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n194), .CLK(clk), .QN(in_reg[2])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[1]  ( .D(n193), .CLK(clk), .QN(in_reg[1])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[0]  ( .D(n192), .CLK(clk), .QN(in_reg[0])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[7]  ( .D(n191), .CLK(clk), .QN(w_reg[7]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[15]  ( .D(n183), .CLK(clk), .QN(out[15]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[14]  ( .D(n209), .CLK(clk), .QN(out[14]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[13]  ( .D(n205), .CLK(clk), .QN(out[13]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[12]  ( .D(n182), .CLK(clk), .QN(out[12]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[11]  ( .D(n181), .CLK(clk), .QN(out[11]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[10]  ( .D(n204), .CLK(clk), .QN(out[10]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[9]  ( .D(n203), .CLK(clk), .QN(out[9]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[8]  ( .D(n202), .CLK(clk), .QN(out[8]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[7]  ( .D(n200), .CLK(clk), .QN(out[7]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[6]  ( .D(n201), .CLK(clk), .QN(out[6]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[5]  ( .D(n208), .CLK(clk), .QN(out[5]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[4]  ( .D(n207), .CLK(clk), .QN(out[4]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[3]  ( .D(n180), .CLK(clk), .QN(out[3]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[2]  ( .D(n179), .CLK(clk), .QN(out[2]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[1]  ( .D(n178), .CLK(clk), .QN(out[1]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[0]  ( .D(n206), .CLK(clk), .QN(out[0]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[7]  ( .D(n199), .CLK(clk), .QN(in_reg[7])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[5]  ( .D(n197), .CLK(clk), .QN(in_reg[5])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[4]  ( .D(n196), .CLK(clk), .QN(in_reg[4])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[6]  ( .D(n190), .CLK(clk), .QN(w_reg[6]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[5]  ( .D(n189), .CLK(clk), .QN(w_reg[5]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[4]  ( .D(n188), .CLK(clk), .QN(w_reg[4]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n187), .CLK(clk), .QN(w_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n186), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[1]  ( .D(n185), .CLK(clk), .QN(w_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[0]  ( .D(n184), .CLK(clk), .QN(w_reg[0]) );
  AOI22xp33_ASAP7_75t_R U212 ( .A1(w_reg[6]), .A2(in_reg[2]), .B1(in_reg[3]), 
        .B2(w_reg[5]), .Y(n258) );
  AOI22xp33_ASAP7_75t_R U213 ( .A1(in_reg[3]), .A2(w_reg[2]), .B1(in_reg[2]), 
        .B2(w_reg[3]), .Y(n213) );
  AOI22xp33_ASAP7_75t_R U214 ( .A1(w_reg[5]), .A2(in_reg[0]), .B1(w_reg[4]), 
        .B2(in_reg[1]), .Y(n214) );
  AOI22xp33_ASAP7_75t_R U215 ( .A1(in_reg[3]), .A2(w_reg[1]), .B1(in_reg[2]), 
        .B2(w_reg[2]), .Y(n220) );
  AOI22xp33_ASAP7_75t_R U216 ( .A1(w_reg[4]), .A2(in_reg[0]), .B1(in_reg[1]), 
        .B2(w_reg[3]), .Y(n221) );
  AOI22xp33_ASAP7_75t_R U217 ( .A1(w_reg[7]), .A2(in_reg[0]), .B1(w_reg[5]), 
        .B2(in_reg[2]), .Y(n232) );
  AOI22xp33_ASAP7_75t_R U218 ( .A1(w_reg[6]), .A2(in_reg[1]), .B1(in_reg[3]), 
        .B2(w_reg[4]), .Y(n231) );
  AOI22xp33_ASAP7_75t_R U219 ( .A1(w_reg[7]), .A2(in_reg[1]), .B1(in_reg[4]), 
        .B2(w_reg[4]), .Y(n259) );
  AOI22xp33_ASAP7_75t_R U220 ( .A1(w_reg[5]), .A2(in_reg[1]), .B1(w_reg[4]), 
        .B2(in_reg[2]), .Y(n216) );
  AOI22xp33_ASAP7_75t_R U221 ( .A1(w_reg[6]), .A2(in_reg[0]), .B1(in_reg[3]), 
        .B2(w_reg[3]), .Y(n215) );
  AOI22xp33_ASAP7_75t_R U222 ( .A1(w_reg[7]), .A2(in_reg[4]), .B1(in_reg[5]), 
        .B2(w_reg[6]), .Y(n316) );
  OAI21xp33_ASAP7_75t_R U223 ( .A1(n363), .A2(n368), .B(n351), .Y(n353) );
  OAI21xp33_ASAP7_75t_R U224 ( .A1(n224), .A2(n223), .B(n379), .Y(n222) );
  AOI21xp33_ASAP7_75t_R U225 ( .A1(n368), .A2(n367), .B(n366), .Y(n374) );
  OAI21xp33_ASAP7_75t_R U226 ( .A1(n267), .A2(n383), .B(n305), .Y(n202) );
  OAI21xp33_ASAP7_75t_R U227 ( .A1(n309), .A2(n308), .B(n326), .Y(n204) );
  OAI21xp33_ASAP7_75t_R U228 ( .A1(n329), .A2(n328), .B(n343), .Y(n181) );
  OAI21xp33_ASAP7_75t_R U229 ( .A1(n346), .A2(n345), .B(n356), .Y(n182) );
  OAI21xp33_ASAP7_75t_R U230 ( .A1(n359), .A2(n358), .B(n361), .Y(n205) );
  INVxp33_ASAP7_75t_R U231 ( .A(w[0]), .Y(n184) );
  INVxp33_ASAP7_75t_R U232 ( .A(in[3]), .Y(n195) );
  INVxp33_ASAP7_75t_R U233 ( .A(in[2]), .Y(n194) );
  INVxp33_ASAP7_75t_R U234 ( .A(in[1]), .Y(n193) );
  INVxp33_ASAP7_75t_R U235 ( .A(in[6]), .Y(n198) );
  INVxp33_ASAP7_75t_R U236 ( .A(w[7]), .Y(n191) );
  INVxp33_ASAP7_75t_R U237 ( .A(in[7]), .Y(n199) );
  INVxp33_ASAP7_75t_R U238 ( .A(in[5]), .Y(n197) );
  INVxp33_ASAP7_75t_R U239 ( .A(in[0]), .Y(n192) );
  INVxp33_ASAP7_75t_R U240 ( .A(in[4]), .Y(n196) );
  INVxp33_ASAP7_75t_R U241 ( .A(w[2]), .Y(n186) );
  INVxp33_ASAP7_75t_R U242 ( .A(w[1]), .Y(n185) );
  INVxp33_ASAP7_75t_R U243 ( .A(w[6]), .Y(n190) );
  INVxp33_ASAP7_75t_R U244 ( .A(w[5]), .Y(n189) );
  INVxp33_ASAP7_75t_R U245 ( .A(w[4]), .Y(n188) );
  INVxp33_ASAP7_75t_R U246 ( .A(w[3]), .Y(n187) );
  NAND2xp33_ASAP7_75t_R U247 ( .A(in_reg[0]), .B(w_reg[0]), .Y(n206) );
  AOI22xp33_ASAP7_75t_R U248 ( .A1(in_reg[1]), .A2(w_reg[0]), .B1(in_reg[0]), 
        .B2(w_reg[1]), .Y(n178) );
  INVxp33_ASAP7_75t_R U249 ( .A(in_reg[1]), .Y(n211) );
  INVxp33_ASAP7_75t_R U250 ( .A(w_reg[2]), .Y(n245) );
  AOI22xp33_ASAP7_75t_R U251 ( .A1(in_reg[3]), .A2(w_reg[0]), .B1(in_reg[0]), 
        .B2(w_reg[3]), .Y(n210) );
  OAI21xp33_ASAP7_75t_R U252 ( .A1(n211), .A2(n245), .B(n210), .Y(n212) );
  AOI21xp33_ASAP7_75t_R U253 ( .A1(in_reg[2]), .A2(w_reg[1]), .B(n212), .Y(
        n180) );
  NAND2xp33_ASAP7_75t_R U254 ( .A(n214), .B(n213), .Y(n223) );
  NAND3xp33_ASAP7_75t_R U255 ( .A(in_reg[4]), .B(w_reg[1]), .C(n223), .Y(n228)
         );
  NAND2xp33_ASAP7_75t_R U256 ( .A(n216), .B(n215), .Y(n226) );
  NAND2xp33_ASAP7_75t_R U257 ( .A(in_reg[4]), .B(w_reg[2]), .Y(n217) );
  HAxp5_ASAP7_75t_R U258 ( .A(n226), .B(n217), .SN(n218) );
  INVxp33_ASAP7_75t_R U259 ( .A(n218), .Y(n227) );
  HAxp5_ASAP7_75t_R U260 ( .A(n228), .B(n227), .SN(n219) );
  INVxp33_ASAP7_75t_R U261 ( .A(n219), .Y(n240) );
  NAND3xp33_ASAP7_75t_R U262 ( .A(in_reg[5]), .B(w_reg[1]), .C(n240), .Y(n225)
         );
  NAND2xp33_ASAP7_75t_R U263 ( .A(in_reg[4]), .B(w_reg[1]), .Y(n224) );
  NAND2xp33_ASAP7_75t_R U264 ( .A(n221), .B(n220), .Y(n380) );
  NAND3xp33_ASAP7_75t_R U265 ( .A(in_reg[4]), .B(w_reg[0]), .C(n380), .Y(n379)
         );
  AO21x1_ASAP7_75t_R U266 ( .A1(n224), .A2(n223), .B(n222), .Y(n378) );
  NAND3xp33_ASAP7_75t_R U267 ( .A(n378), .B(w_reg[0]), .C(in_reg[5]), .Y(n377)
         );
  NAND2xp33_ASAP7_75t_R U268 ( .A(n225), .B(n377), .Y(n246) );
  NAND3xp33_ASAP7_75t_R U269 ( .A(in_reg[4]), .B(w_reg[2]), .C(n226), .Y(n230)
         );
  OR2x2_ASAP7_75t_R U270 ( .A(n228), .B(n227), .Y(n229) );
  NAND2xp33_ASAP7_75t_R U271 ( .A(n230), .B(n229), .Y(n252) );
  NAND2xp33_ASAP7_75t_R U272 ( .A(n232), .B(n231), .Y(n251) );
  NAND2xp33_ASAP7_75t_R U273 ( .A(in_reg[4]), .B(w_reg[3]), .Y(n233) );
  HAxp5_ASAP7_75t_R U274 ( .A(n251), .B(n233), .SN(n253) );
  HAxp5_ASAP7_75t_R U275 ( .A(n252), .B(n253), .SN(n244) );
  NAND2xp33_ASAP7_75t_R U276 ( .A(in_reg[5]), .B(w_reg[2]), .Y(n234) );
  HAxp5_ASAP7_75t_R U277 ( .A(n244), .B(n234), .SN(n247) );
  HAxp5_ASAP7_75t_R U278 ( .A(n246), .B(n247), .SN(n235) );
  NAND3xp33_ASAP7_75t_R U279 ( .A(in_reg[6]), .B(w_reg[1]), .C(n235), .Y(n243)
         );
  INVxp33_ASAP7_75t_R U280 ( .A(n235), .Y(n237) );
  NAND3xp33_ASAP7_75t_R U281 ( .A(n237), .B(in_reg[6]), .C(w_reg[1]), .Y(n236)
         );
  A2O1A1Ixp33_ASAP7_75t_R U282 ( .A1(w_reg[1]), .A2(in_reg[6]), .B(n237), .C(
        n236), .Y(n238) );
  INVxp33_ASAP7_75t_R U283 ( .A(n238), .Y(n265) );
  NAND2xp33_ASAP7_75t_R U284 ( .A(in_reg[5]), .B(w_reg[1]), .Y(n239) );
  FAx1_ASAP7_75t_R U285 ( .A(n240), .B(n239), .CI(n377), .SN(n241) );
  INVxp33_ASAP7_75t_R U286 ( .A(n241), .Y(n382) );
  NAND3xp33_ASAP7_75t_R U287 ( .A(in_reg[6]), .B(w_reg[0]), .C(n382), .Y(n381)
         );
  OR2x2_ASAP7_75t_R U288 ( .A(n265), .B(n381), .Y(n242) );
  NAND2xp33_ASAP7_75t_R U289 ( .A(n243), .B(n242), .Y(n280) );
  INVxp33_ASAP7_75t_R U290 ( .A(in_reg[5]), .Y(n315) );
  NOR3xp33_ASAP7_75t_R U291 ( .A(n315), .B(n245), .C(n244), .Y(n250) );
  INVxp33_ASAP7_75t_R U292 ( .A(n246), .Y(n248) );
  NOR2xp33_ASAP7_75t_R U293 ( .A(n248), .B(n247), .Y(n249) );
  NOR2xp33_ASAP7_75t_R U294 ( .A(n250), .B(n249), .Y(n274) );
  INVxp33_ASAP7_75t_R U295 ( .A(n274), .Y(n261) );
  NAND3xp33_ASAP7_75t_R U296 ( .A(in_reg[4]), .B(w_reg[3]), .C(n251), .Y(n255)
         );
  NAND2xp33_ASAP7_75t_R U297 ( .A(n253), .B(n252), .Y(n254) );
  NAND2xp33_ASAP7_75t_R U298 ( .A(n255), .B(n254), .Y(n268) );
  INVxp33_ASAP7_75t_R U299 ( .A(n268), .Y(n257) );
  NAND3xp33_ASAP7_75t_R U300 ( .A(n259), .B(n257), .C(n258), .Y(n256) );
  A2O1A1Ixp33_ASAP7_75t_R U301 ( .A1(n259), .A2(n258), .B(n257), .C(n256), .Y(
        n271) );
  NAND2xp33_ASAP7_75t_R U302 ( .A(in_reg[5]), .B(w_reg[3]), .Y(n260) );
  HAxp5_ASAP7_75t_R U303 ( .A(n271), .B(n260), .SN(n273) );
  HAxp5_ASAP7_75t_R U304 ( .A(n261), .B(n273), .SN(n279) );
  NAND2xp33_ASAP7_75t_R U305 ( .A(in_reg[6]), .B(w_reg[2]), .Y(n262) );
  HAxp5_ASAP7_75t_R U306 ( .A(n279), .B(n262), .SN(n281) );
  INVxp33_ASAP7_75t_R U307 ( .A(n281), .Y(n263) );
  HAxp5_ASAP7_75t_R U308 ( .A(n280), .B(n263), .SN(n304) );
  NAND2xp33_ASAP7_75t_R U309 ( .A(w_reg[1]), .B(in_reg[7]), .Y(n264) );
  HAxp5_ASAP7_75t_R U310 ( .A(n304), .B(n264), .SN(n267) );
  INVxp33_ASAP7_75t_R U311 ( .A(w_reg[0]), .Y(n266) );
  INVxp33_ASAP7_75t_R U312 ( .A(in_reg[7]), .Y(n372) );
  HAxp5_ASAP7_75t_R U313 ( .A(n265), .B(n381), .SN(n385) );
  NOR3xp33_ASAP7_75t_R U314 ( .A(n266), .B(n372), .C(n385), .Y(n383) );
  NAND2xp33_ASAP7_75t_R U315 ( .A(n267), .B(n383), .Y(n305) );
  AO21x1_ASAP7_75t_R U316 ( .A1(w_reg[4]), .A2(n268), .B(w_reg[5]), .Y(n269)
         );
  AOI222xp33_ASAP7_75t_R U317 ( .A1(in_reg[3]), .A2(w_reg[6]), .B1(in_reg[2]), 
        .B2(w_reg[7]), .C1(n269), .C2(in_reg[4]), .Y(n288) );
  NAND2xp33_ASAP7_75t_R U318 ( .A(in_reg[5]), .B(w_reg[4]), .Y(n270) );
  HAxp5_ASAP7_75t_R U319 ( .A(n288), .B(n270), .SN(n289) );
  INVxp33_ASAP7_75t_R U320 ( .A(w_reg[3]), .Y(n272) );
  NOR3xp33_ASAP7_75t_R U321 ( .A(n315), .B(n272), .C(n271), .Y(n276) );
  NOR2xp33_ASAP7_75t_R U322 ( .A(n274), .B(n273), .Y(n275) );
  NOR2xp33_ASAP7_75t_R U323 ( .A(n276), .B(n275), .Y(n290) );
  XOR2xp5_ASAP7_75t_R U324 ( .A(n289), .B(n290), .Y(n278) );
  NAND3xp33_ASAP7_75t_R U325 ( .A(in_reg[6]), .B(w_reg[3]), .C(n278), .Y(n285)
         );
  NAND2xp33_ASAP7_75t_R U326 ( .A(in_reg[6]), .B(w_reg[3]), .Y(n277) );
  HAxp5_ASAP7_75t_R U327 ( .A(n278), .B(n277), .SN(n298) );
  NAND3xp33_ASAP7_75t_R U328 ( .A(in_reg[6]), .B(w_reg[2]), .C(n279), .Y(n283)
         );
  NAND2xp33_ASAP7_75t_R U329 ( .A(n281), .B(n280), .Y(n282) );
  NAND2xp33_ASAP7_75t_R U330 ( .A(n283), .B(n282), .Y(n300) );
  NAND2xp33_ASAP7_75t_R U331 ( .A(n298), .B(n300), .Y(n284) );
  NAND2xp33_ASAP7_75t_R U332 ( .A(n285), .B(n284), .Y(n311) );
  AO22x1_ASAP7_75t_R U333 ( .A1(w_reg[7]), .A2(in_reg[3]), .B1(w_reg[6]), .B2(
        in_reg[4]), .Y(n286) );
  NAND3xp33_ASAP7_75t_R U334 ( .A(n286), .B(in_reg[5]), .C(w_reg[5]), .Y(n321)
         );
  A2O1A1Ixp33_ASAP7_75t_R U335 ( .A1(in_reg[5]), .A2(w_reg[5]), .B(n286), .C(
        n321), .Y(n318) );
  INVxp33_ASAP7_75t_R U336 ( .A(w_reg[4]), .Y(n287) );
  NOR3xp33_ASAP7_75t_R U337 ( .A(n288), .B(n287), .C(n315), .Y(n292) );
  NOR2xp33_ASAP7_75t_R U338 ( .A(n290), .B(n289), .Y(n291) );
  NOR2xp33_ASAP7_75t_R U339 ( .A(n292), .B(n291), .Y(n319) );
  INVxp33_ASAP7_75t_R U340 ( .A(n319), .Y(n293) );
  HAxp5_ASAP7_75t_R U341 ( .A(n318), .B(n293), .SN(n310) );
  INVxp33_ASAP7_75t_R U342 ( .A(n310), .Y(n295) );
  NAND3xp33_ASAP7_75t_R U343 ( .A(n295), .B(in_reg[6]), .C(w_reg[4]), .Y(n294)
         );
  A2O1A1Ixp33_ASAP7_75t_R U344 ( .A1(w_reg[4]), .A2(in_reg[6]), .B(n295), .C(
        n294), .Y(n312) );
  INVxp33_ASAP7_75t_R U345 ( .A(n312), .Y(n296) );
  HAxp5_ASAP7_75t_R U346 ( .A(n311), .B(n296), .SN(n325) );
  NAND2xp33_ASAP7_75t_R U347 ( .A(w_reg[3]), .B(in_reg[7]), .Y(n297) );
  HAxp5_ASAP7_75t_R U348 ( .A(n325), .B(n297), .SN(n309) );
  INVxp33_ASAP7_75t_R U349 ( .A(n298), .Y(n299) );
  HAxp5_ASAP7_75t_R U350 ( .A(n300), .B(n299), .SN(n301) );
  NAND3xp33_ASAP7_75t_R U351 ( .A(w_reg[2]), .B(in_reg[7]), .C(n301), .Y(n307)
         );
  INVxp33_ASAP7_75t_R U352 ( .A(n301), .Y(n303) );
  NAND3xp33_ASAP7_75t_R U353 ( .A(n303), .B(w_reg[2]), .C(in_reg[7]), .Y(n302)
         );
  A2O1A1Ixp33_ASAP7_75t_R U354 ( .A1(in_reg[7]), .A2(w_reg[2]), .B(n303), .C(
        n302), .Y(n371) );
  NAND3xp33_ASAP7_75t_R U355 ( .A(w_reg[1]), .B(in_reg[7]), .C(n304), .Y(n306)
         );
  NAND2xp33_ASAP7_75t_R U356 ( .A(n306), .B(n305), .Y(n370) );
  NAND2xp33_ASAP7_75t_R U357 ( .A(n371), .B(n370), .Y(n369) );
  NAND2xp33_ASAP7_75t_R U358 ( .A(n307), .B(n369), .Y(n308) );
  NAND2xp33_ASAP7_75t_R U359 ( .A(n309), .B(n308), .Y(n326) );
  NAND3xp33_ASAP7_75t_R U360 ( .A(in_reg[6]), .B(w_reg[4]), .C(n310), .Y(n314)
         );
  NAND2xp33_ASAP7_75t_R U361 ( .A(n312), .B(n311), .Y(n313) );
  NAND2xp33_ASAP7_75t_R U362 ( .A(n314), .B(n313), .Y(n337) );
  AND2x2_ASAP7_75t_R U363 ( .A(w_reg[6]), .B(in_reg[4]), .Y(n317) );
  INVxp33_ASAP7_75t_R U364 ( .A(w_reg[7]), .Y(n373) );
  NOR2xp33_ASAP7_75t_R U365 ( .A(n373), .B(n315), .Y(n332) );
  AO21x1_ASAP7_75t_R U366 ( .A1(n317), .A2(n332), .B(n316), .Y(n330) );
  OR2x2_ASAP7_75t_R U367 ( .A(n319), .B(n318), .Y(n320) );
  AND2x2_ASAP7_75t_R U368 ( .A(n321), .B(n320), .Y(n331) );
  HAxp5_ASAP7_75t_R U369 ( .A(n330), .B(n331), .SN(n335) );
  NAND3xp33_ASAP7_75t_R U370 ( .A(n335), .B(in_reg[6]), .C(w_reg[5]), .Y(n322)
         );
  A2O1A1Ixp33_ASAP7_75t_R U371 ( .A1(w_reg[5]), .A2(in_reg[6]), .B(n335), .C(
        n322), .Y(n338) );
  INVxp33_ASAP7_75t_R U372 ( .A(n338), .Y(n323) );
  HAxp5_ASAP7_75t_R U373 ( .A(n337), .B(n323), .SN(n342) );
  NAND2xp33_ASAP7_75t_R U374 ( .A(w_reg[4]), .B(in_reg[7]), .Y(n324) );
  HAxp5_ASAP7_75t_R U375 ( .A(n342), .B(n324), .SN(n329) );
  NAND3xp33_ASAP7_75t_R U376 ( .A(w_reg[3]), .B(in_reg[7]), .C(n325), .Y(n327)
         );
  NAND2xp33_ASAP7_75t_R U377 ( .A(n327), .B(n326), .Y(n328) );
  NAND2xp33_ASAP7_75t_R U378 ( .A(n329), .B(n328), .Y(n343) );
  NOR2xp33_ASAP7_75t_R U379 ( .A(n331), .B(n330), .Y(n333) );
  A2O1A1Ixp33_ASAP7_75t_R U380 ( .A1(in_reg[4]), .A2(w_reg[6]), .B(n333), .C(
        n332), .Y(n368) );
  A2O1A1Ixp33_ASAP7_75t_R U381 ( .A1(in_reg[5]), .A2(w_reg[7]), .B(n333), .C(
        n368), .Y(n349) );
  NAND3xp33_ASAP7_75t_R U382 ( .A(n349), .B(in_reg[6]), .C(w_reg[6]), .Y(n334)
         );
  A2O1A1Ixp33_ASAP7_75t_R U383 ( .A1(w_reg[6]), .A2(in_reg[6]), .B(n349), .C(
        n334), .Y(n348) );
  INVxp33_ASAP7_75t_R U384 ( .A(n335), .Y(n336) );
  NAND3xp33_ASAP7_75t_R U385 ( .A(in_reg[6]), .B(w_reg[5]), .C(n336), .Y(n340)
         );
  NAND2xp33_ASAP7_75t_R U386 ( .A(n338), .B(n337), .Y(n339) );
  NAND2xp33_ASAP7_75t_R U387 ( .A(n340), .B(n339), .Y(n347) );
  XOR2xp5_ASAP7_75t_R U388 ( .A(n348), .B(n347), .Y(n355) );
  NAND2xp33_ASAP7_75t_R U389 ( .A(w_reg[5]), .B(in_reg[7]), .Y(n341) );
  HAxp5_ASAP7_75t_R U390 ( .A(n355), .B(n341), .SN(n346) );
  NAND3xp33_ASAP7_75t_R U391 ( .A(w_reg[4]), .B(in_reg[7]), .C(n342), .Y(n344)
         );
  NAND2xp33_ASAP7_75t_R U392 ( .A(n344), .B(n343), .Y(n345) );
  NAND2xp33_ASAP7_75t_R U393 ( .A(n346), .B(n345), .Y(n356) );
  NAND2xp33_ASAP7_75t_R U394 ( .A(n348), .B(n347), .Y(n363) );
  INVxp33_ASAP7_75t_R U395 ( .A(n349), .Y(n365) );
  NAND3xp33_ASAP7_75t_R U396 ( .A(in_reg[6]), .B(w_reg[6]), .C(n365), .Y(n350)
         );
  NAND3xp33_ASAP7_75t_R U397 ( .A(n363), .B(n350), .C(n368), .Y(n351) );
  NAND3xp33_ASAP7_75t_R U398 ( .A(n353), .B(w_reg[7]), .C(in_reg[6]), .Y(n352)
         );
  A2O1A1Ixp33_ASAP7_75t_R U399 ( .A1(in_reg[6]), .A2(w_reg[7]), .B(n353), .C(
        n352), .Y(n360) );
  NAND2xp33_ASAP7_75t_R U400 ( .A(w_reg[6]), .B(in_reg[7]), .Y(n354) );
  HAxp5_ASAP7_75t_R U401 ( .A(n360), .B(n354), .SN(n359) );
  NAND3xp33_ASAP7_75t_R U402 ( .A(w_reg[5]), .B(in_reg[7]), .C(n355), .Y(n357)
         );
  NAND2xp33_ASAP7_75t_R U403 ( .A(n357), .B(n356), .Y(n358) );
  NAND2xp33_ASAP7_75t_R U404 ( .A(n359), .B(n358), .Y(n361) );
  NAND3xp33_ASAP7_75t_R U405 ( .A(w_reg[6]), .B(n360), .C(in_reg[7]), .Y(n362)
         );
  NAND2xp33_ASAP7_75t_R U406 ( .A(n362), .B(n361), .Y(n375) );
  INVxp33_ASAP7_75t_R U407 ( .A(n363), .Y(n364) );
  A2O1A1Ixp33_ASAP7_75t_R U408 ( .A1(n365), .A2(w_reg[6]), .B(n364), .C(
        w_reg[7]), .Y(n367) );
  INVxp33_ASAP7_75t_R U409 ( .A(in_reg[6]), .Y(n366) );
  AOI22xp33_ASAP7_75t_R U410 ( .A1(w_reg[7]), .A2(n375), .B1(in_reg[7]), .B2(
        n374), .Y(n183) );
  OAI21xp33_ASAP7_75t_R U411 ( .A1(n371), .A2(n370), .B(n369), .Y(n203) );
  AOI222xp33_ASAP7_75t_R U412 ( .A1(w_reg[2]), .A2(in_reg[0]), .B1(w_reg[0]), 
        .B2(in_reg[2]), .C1(in_reg[1]), .C2(w_reg[1]), .Y(n179) );
  NOR2xp33_ASAP7_75t_R U413 ( .A(n373), .B(n372), .Y(n376) );
  FAx1_ASAP7_75t_R U414 ( .A(n376), .B(n375), .CI(n374), .SN(n209) );
  A2O1A1Ixp33_ASAP7_75t_R U415 ( .A1(w_reg[0]), .A2(in_reg[5]), .B(n378), .C(
        n377), .Y(n208) );
  A2O1A1Ixp33_ASAP7_75t_R U416 ( .A1(in_reg[4]), .A2(w_reg[0]), .B(n380), .C(
        n379), .Y(n207) );
  A2O1A1Ixp33_ASAP7_75t_R U417 ( .A1(w_reg[0]), .A2(in_reg[6]), .B(n382), .C(
        n381), .Y(n201) );
  NAND2xp33_ASAP7_75t_R U418 ( .A(w_reg[0]), .B(in_reg[7]), .Y(n384) );
  AO21x1_ASAP7_75t_R U419 ( .A1(n385), .A2(n384), .B(n383), .Y(n200) );
endmodule

